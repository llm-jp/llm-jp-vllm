import json

import pytest

from conftest import MULTIBYTE_CHAR_IDS, FakeLlmJpChatV5eTokenizer, run_vllm_parser

pytest.importorskip("vllm")

from vllm.entrypoints.openai.responses.protocol import ResponsesRequest  # noqa: E402

from llm_jp_vllm.llm_jp_chat_v5e.tool_parser import (  # noqa: E402
    ChatCompletionRequest,
    DeltaMessage,
    LlmJpChatV5eToolParser,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {}},
        },
    }
    for name in ("get_weather", "get_time")
]

PARALLEL_TOOL_CALL_TRACE = (
    "<|output|>think\nTwo cities and the time.<|end|>"
    + '<|output|>tool\ncall_0\nget_weather\n{"city": "東京"}<|end|>'
    + '<|output|>tool\ncall_1\nget_time\n{"timezone": "Asia/Tokyo"}<|end|>'
    + '<|output|>tool\ncall_2\nget_weather\n{\n  "city": "大阪"\n}<|end|>'
    + "<|return|>"
)


@pytest.fixture
def tool_parser(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
) -> LlmJpChatV5eToolParser:
    return LlmJpChatV5eToolParser(fake_v5e_tokenizer)


@pytest.fixture
def chat_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(model="llm-jp-chat-v5e", messages=[], tools=TOOLS)


def output_text(tokenizer: FakeLlmJpChatV5eTokenizer, trace: str) -> str:
    """The text vLLM detokenizes: special tokens kept, stop token left out."""
    token_ids = tokenizer.encode(trace)
    if token_ids[-1] == 12:
        token_ids = token_ids[:-1]
    return tokenizer.decode(token_ids)


def stream_tokens(
    tool_parser: LlmJpChatV5eToolParser,
    chat_request: ChatCompletionRequest,
    content_ids: list[int],
    chunk_size: int = 1,
) -> list[DeltaMessage]:
    """Feed tokens chunk by chunk and collect the emitted deltas."""
    deltas: list[DeltaMessage] = []
    for start in range(0, len(content_ids), chunk_size):
        end = min(start + chunk_size, len(content_ids))
        delta = tool_parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="",
            delta_text="",
            previous_token_ids=content_ids[:start],
            current_token_ids=content_ids[:end],
            delta_token_ids=content_ids[start:end],
            request=chat_request,
        )
        if delta is not None:
            deltas.append(delta)
    return deltas


def reconstruct_tool_calls(deltas: list[DeltaMessage]) -> list[tuple[str, str, str]]:
    """Reassemble (id, name, arguments) per call index from the deltas."""
    ids: dict[int, str] = {}
    names: dict[int, str] = {}
    arguments: dict[int, str] = {}
    for delta in deltas:
        for tool_delta in delta.tool_calls:
            if tool_delta.id:
                ids[tool_delta.index] = tool_delta.id
            if tool_delta.function.name:
                names[tool_delta.index] = tool_delta.function.name
            if tool_delta.function.arguments:
                arguments[tool_delta.index] = (
                    arguments.get(tool_delta.index, "") + tool_delta.function.arguments
                )
    return [
        (ids[index], names[index], arguments.get(index, "")) for index in sorted(names)
    ]


@pytest.mark.parametrize(
    ("trace", "expected_calls", "expected_content"),
    [
        pytest.param(
            PARALLEL_TOOL_CALL_TRACE,
            [
                ("call_0", "get_weather", '{"city": "東京"}'),
                ("call_1", "get_time", '{"timezone": "Asia/Tokyo"}'),
                ("call_2", "get_weather", '{"city": "大阪"}'),
            ],
            None,
            id="parallel",
        ),
        pytest.param(
            "<|output|>answer\nLet me check.<|end|>"
            + "<|output|>tool\ncall_0\nget_time\n{}<|end|>",
            [("call_0", "get_time", "{}")],
            "Let me check.",
            id="answer-and-tool",
        ),
        pytest.param(
            "<|output|>tool\ncall_0\nget_time\n<|end|>",
            [("call_0", "get_time", "{}")],
            None,
            id="empty-arguments",
        ),
        pytest.param(
            "<|output|>tool\ncall_0\nget_weather\n{city: Tokyo}<|end|>",
            [("call_0", "get_weather", "{city: Tokyo}")],
            None,
            id="invalid-json-arguments-pass-through",
        ),
        pytest.param(
            '<|output|>tool\ncall_0\nget_weather\n{"city": "Tok',
            [("call_0", "get_weather", '{"city": "Tok')],
            None,
            id="truncated-call-keeps-partial-arguments",
        ),
    ],
)
def test_extract_tool_calls(
    tool_parser,
    chat_request,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    trace: str,
    expected_calls: list[tuple[str, str, str]],
    expected_content: str | None,
) -> None:
    result = tool_parser.extract_tool_calls(
        output_text(fake_v5e_tokenizer, trace), chat_request
    )

    assert result.tools_called is True
    assert result.content == expected_content
    # The ids are the model's own.
    assert [
        (tool_call.id, tool_call.function.name, tool_call.function.arguments)
        for tool_call in result.tool_calls
    ] == expected_calls


@pytest.mark.parametrize(
    ("trace", "expected_content"),
    [
        pytest.param(
            '<|output|>tool\nget_weather\n{"city": "Tokyo"}<|end|>',
            'get_weather\n{"city": "Tokyo"}',
            id="missing-id",
        ),
        pytest.param(
            '<|output|>tool\nget_weather\n{\n  "city": "Tokyo"\n}<|end|>',
            'get_weather\n{\n  "city": "Tokyo"\n}',
            id="missing-id-with-multi-line-arguments",
        ),
        pytest.param(
            "<|output|>answer\nChecking.<|end|>"
            + '<|output|>tool\n\nget_weather\n{"city": "Tokyo"}<|end|>',
            'Checking.\n\nget_weather\n{"city": "Tokyo"}',
            id="empty-id",
        ),
        pytest.param(
            '<|output|>answer\nChecking.<|end|><|output|>tool\nget_weather\n{"ci',
            "Checking.",
            id="cut-off-call-without-id-is-dropped",
        ),
    ],
)
def test_extract_tool_calls_never_invents_ids(
    tool_parser,
    chat_request,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    trace: str,
    expected_content: str,
) -> None:
    result = tool_parser.extract_tool_calls(
        output_text(fake_v5e_tokenizer, trace), chat_request
    )

    assert result.tools_called is False
    assert result.tool_calls == []
    assert result.content == expected_content


def test_adjust_request_for_chat_completions(tool_parser, chat_request) -> None:
    adjusted = tool_parser.adjust_request(chat_request)

    assert adjusted.skip_special_tokens is False
    assert 12 in adjusted.stop_token_ids  # <|return|>


def test_adjust_request_skips_json_constraints_for_required(tool_parser) -> None:
    request = ChatCompletionRequest(
        model="llm-jp-chat-v5e", messages=[], tools=TOOLS, tool_choice="required"
    )

    adjusted = tool_parser.adjust_request(request)

    # Bare-JSON structured outputs would conflict with the message syntax.
    assert adjusted.structured_outputs is None
    assert adjusted.skip_special_tokens is False


def test_adjust_request_ignores_responses_api_requests(tool_parser) -> None:
    # ResponsesRequest has no stop_token_ids; the adjustments only apply
    # to Chat Completions requests.
    request = ResponsesRequest(
        input="Hi", tools=[{"type": "function", "name": "echo", "parameters": {}}]
    )

    adjusted = tool_parser.adjust_request(request)

    assert adjusted.skip_special_tokens is True


def test_streaming_delta_protocol(
    tool_parser, chat_request, fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer
) -> None:
    deltas = stream_tokens(
        tool_parser, chat_request, fake_v5e_tokenizer.encode(PARALLEL_TOOL_CALL_TRACE)
    )

    expected = [
        ("call_0", "get_weather"),
        ("call_1", "get_time"),
        ("call_2", "get_weather"),
    ]
    opened: list[int] = []
    for tool_delta in (d for delta in deltas for d in delta.tool_calls):
        if tool_delta.index == len(opened):
            # The first delta of a call carries id/type/name, exactly once.
            assert (tool_delta.id, tool_delta.function.name) == expected[
                tool_delta.index
            ]
            assert tool_delta.type == "function"
            opened.append(tool_delta.index)
        else:
            # Argument deltas only ever extend the newest call (the
            # serving layer flushes only the last call at end of stream).
            assert tool_delta.index == len(opened) - 1
            assert not tool_delta.id and not tool_delta.function.name
    assert opened == [0, 1, 2]
    assert "".join(delta.reasoning or "" for delta in deltas) == (
        "Two cities and the time."
    )


@pytest.mark.parametrize(
    ("trace", "expected_calls", "expected_content", "expected_reasoning"),
    [
        pytest.param(
            "<|output|>tool\ncall_0\nget_time\n{}<|end|>"
            + "<|output|>think\nLate reasoning<|end|>",
            [("call_0", "get_time", "{}")],
            "",
            "Late reasoning",
            id="late-think-routes-to-reasoning",
        ),
        pytest.param(
            "<|output|>tool\ncall_0\nget_time\n<|end|>",
            [("call_0", "get_time", "{}")],
            "",
            "",
            id="empty-arguments-stream-as-json",
        ),
        pytest.param(
            '<|output|>tool\nget_weather\n{\n  "city": "Tokyo"\n}<|end|>'
            + "<|output|>answer\nDone<|end|>",
            [],
            'get_weather\n{\n  "city": "Tokyo"\n}\nDone',
            "",
            id="call-without-id-is-content",
        ),
        pytest.param(
            '<|output|>tool\nget_weather\n{"ci<|return|>',
            [],
            "",
            "",
            id="cut-off-call-without-id-is-dropped",
        ),
    ],
)
def test_streaming_reconstructs_tool_calls(
    tool_parser,
    chat_request,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    trace: str,
    expected_calls: list[tuple[str, str, str]],
    expected_content: str,
    expected_reasoning: str,
) -> None:
    deltas = stream_tokens(tool_parser, chat_request, fake_v5e_tokenizer.encode(trace))

    assert reconstruct_tool_calls(deltas) == expected_calls
    assert "".join(delta.content or "" for delta in deltas) == expected_content
    assert "".join(delta.reasoning or "" for delta in deltas) == expected_reasoning


def test_streaming_treats_marker_lookalike_text_as_arguments(
    tool_parser, chat_request, fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer
) -> None:
    # Arguments that spell out special tokens are encoded as text; only
    # the dedicated <|end|> id closes the call.
    arguments = '{"text": "<|end|><|output|>answer\\nX<|return|>"}'
    content_ids = (
        [9]
        + fake_v5e_tokenizer.encode_text(f"tool\ncall_0\necho\n{arguments}")
        + [10, 12]
    )

    deltas = stream_tokens(tool_parser, chat_request, content_ids)

    assert reconstruct_tool_calls(deltas) == [("call_0", "echo", arguments)]


@pytest.mark.parametrize("chunk_size", [1, 2, 4])
def test_streaming_withholds_split_multibyte_in_arguments(
    tool_parser,
    chat_request,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    chunk_size: int,
) -> None:
    # Premise: the ids are the byte tokens of "あ" (see conftest).
    assert fake_v5e_tokenizer.decode(list(MULTIBYTE_CHAR_IDS)) == "あ"

    content_ids = (
        fake_v5e_tokenizer.encode('<|output|>tool\ncall_0\necho\n{"text": "')
        + list(MULTIBYTE_CHAR_IDS) * 2
        # Long enough for the incremental decode to continue past the
        # multi-byte characters.
        + fake_v5e_tokenizer.encode_text('yes"}')[1:]
        + [10, 12]
    )

    deltas = stream_tokens(tool_parser, chat_request, content_ids, chunk_size)

    assert reconstruct_tool_calls(deltas) == [("call_0", "echo", '{"text": "ああyes"}')]
    assert all(
        "�" not in (tool_delta.function.arguments or "")
        for delta in deltas
        for tool_delta in delta.tool_calls
    )


def test_streaming_state_resets_between_streams(
    tool_parser, chat_request, fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer
) -> None:
    content_ids = fake_v5e_tokenizer.encode(
        '<|output|>tool\ncall_0\nget_weather\n{"city": "Tokyo"}<|end|><|return|>'
    )
    stream_tokens(tool_parser, chat_request, content_ids)

    deltas = stream_tokens(tool_parser, chat_request, content_ids)

    assert reconstruct_tool_calls(deltas) == [
        ("call_0", "get_weather", '{"city": "Tokyo"}')
    ]
    assert len(tool_parser.prev_tool_call_arr) == 1


def comparable_arguments(arguments: str) -> object:
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return arguments.strip()


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 8])
@pytest.mark.parametrize(
    "trace",
    [
        pytest.param(PARALLEL_TOOL_CALL_TRACE, id="parallel"),
        pytest.param(
            "<|output|>think\nR-1<|end|><|output|>answer\nPreamble<|end|>"
            + "<|output|>tool\ncall_0\nget_time\n{}<|end|>"
            + "<|output|>think\nR-2<|end|><|output|>answer\nAfter<|end|><|return|>",
            id="answers-around-a-call",
        ),
        pytest.param(
            '<|output|>tool\ncall_0\nget_weather\n{"city": "東京"}<|end|><|return|>',
            id="effort-none-call",
        ),
        pytest.param(
            "<|output|>think\nR<|end|><|output|>answer\nA<|end|>"
            + '<|output|>tool\nget_weather\n{"city": "Tokyo"}<|end|>'
            + "<|output|>tool\ncall_1\nget_time\n{}<|end|><|return|>",
            id="call-without-id-among-valid-calls",
        ),
        pytest.param(
            "<|output|>think\nR<|end|><|output|>answer\nA<|end|>"
            + '<|output|>tool\nget_weather\n{"city": "Tokyo"}<|end|><|return|>',
            id="only-calls-without-id",
        ),
        pytest.param(
            "<|output|>think\nR<|end|><|output|>answer\nA<|end|>"
            + '<|output|>tool\ncall_0\nget_weather\n{"city": "Tok',
            id="truncated-call",
        ),
        pytest.param(
            "<|output|>think\nR<|end|><|output|>answer\nNo tools needed.<|end|>"
            + "<|return|>",
            id="no-call",
        ),
    ],
)
def test_vllm_parser_streaming_matches_non_streaming(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    chat_request,
    trace: str,
    chunk_size: int,
) -> None:
    # Equivalence test through vLLM's own Parser composition: the
    # expected values are the non-streaming results.
    (reasoning, content, tool_calls), deltas = run_vllm_parser(
        fake_v5e_tokenizer,
        chat_request,
        fake_v5e_tokenizer.encode(trace),
        chunk_size,
        tool_parser_name="llm_jp_chat_v5e",
    )

    assert "".join(d.reasoning or "" for d in deltas) == (reasoning or "")
    assert "".join(d.content or "" for d in deltas) == (content or "")
    assert [
        (call_id, name, comparable_arguments(arguments))
        for call_id, name, arguments in reconstruct_tool_calls(deltas)
    ] == [
        (call.id, call.name, comparable_arguments(call.arguments))
        for call in tool_calls or []
    ]
    assert "<|" not in (content or "")
