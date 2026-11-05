import pytest

from conftest import (
    MULTIBYTE_CHAR_IDS,
    V5E_PROMPT,
    FakeLlmJpChatV5eTokenizer,
    run_vllm_parser,
)

pytest.importorskip("vllm")

from vllm.entrypoints.generate.base.protocol import DeltaMessage  # noqa: E402
from vllm.entrypoints.openai.chat_completion.protocol import (  # noqa: E402
    ChatCompletionRequest,
)

from llm_jp_vllm.llm_jp_chat_v5e.chat_format import ToolHandover  # noqa: E402
from llm_jp_vllm.llm_jp_chat_v5e.reasoning_parser import (  # noqa: E402
    LlmJpChatV5eReasoningParser,
)


@pytest.fixture
def reasoning_parser(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
) -> LlmJpChatV5eReasoningParser:
    return LlmJpChatV5eReasoningParser(fake_v5e_tokenizer)


def stream_deltas(
    reasoning_parser: LlmJpChatV5eReasoningParser,
    token_ids: list[int],
    chunk_size: int = 1,
) -> list[DeltaMessage | None]:
    """Feed tokens chunk by chunk and collect the per-step deltas."""
    return [
        reasoning_parser.extract_reasoning_streaming(
            "",
            "",
            "",
            token_ids[:start],
            token_ids[: start + chunk_size],
            token_ids[start : start + chunk_size],
        )
        for start in range(0, len(token_ids), chunk_size)
    ]


def joined(deltas: list[DeltaMessage | None]) -> tuple[str, str]:
    return (
        "".join(d.reasoning or "" for d in deltas if d is not None),
        "".join(d.content or "" for d in deltas if d is not None),
    )


@pytest.mark.parametrize(
    ("trace", "expected"),
    [
        pytest.param(
            "<|output|>think\nReasoning<|end|><|output|>answer\nContent<|end|>",
            ("Reasoning", "Content"),
            id="think-and-answer",
        ),
        pytest.param(
            "<|output|>answer\nContent<|end|>",
            (None, "Content"),
            id="effort-none-answer-only",
        ),
        pytest.param(
            "<|output|>think\nR-1<|end|><|output|>answer\nC-1<|end|>"
            + "<|output|>think\nR-2<|end|><|output|>answer\nC-2<|end|>",
            ("R-1\nR-2", "C-1\nC-2"),
            id="multiple-messages-are-joined-by-newlines",
        ),
        pytest.param(
            "<|output|>think\n<|end|><|output|>answer\nContent<|end|>",
            (None, "Content"),
            id="empty-think-is-skipped",
        ),
        pytest.param(
            "<|output|>think\nReasoning<|end|><|output|>answer\nCut off",
            ("Reasoning", "Cut off"),
            id="truncated-answer-is-kept",
        ),
        pytest.param(
            "<|output|>think\nReasoning<|end|><|output|>final\nContent<|end|>",
            ("Reasoning", "Content"),
            id="unsupported-kind-is-kept-as-content",
        ),
        pytest.param(
            "Here is my answer.",
            (None, "Here is my answer."),
            id="marker-less-output-is-plain-content",
        ),
        pytest.param(
            "<|output|>answer\nUse <|start|>, <|call|> or <|end_of_turn|>.<|end|>",
            (None, "Use <|start|>, <|call|> or <|end_of_turn|>."),
            id="other-special-token-strings-stay-in-the-body",
        ),
        pytest.param(
            "<|output|>think\nReasoning<|end|><|output|>answer\nA<|end|>"
            + '<|output|>tool\nget_weather\n{"city": "Tokyo"}<|end|>',
            ("Reasoning", 'A\nget_weather\n{"city": "Tokyo"}'),
            id="call-without-id-is-content",
        ),
        pytest.param(
            "<|output|>think\nR-1<|end|><|output|>answer\nPreamble<|end|>"
            + "<|output|>tool\ncall_0\nf\n{}<|end|>"
            + "<|output|>think\nR-2<|end|>",
            (
                "R-1\nR-2",
                "<|output|> answer\nPreamble<|end|>"
                + "<|output|> tool\ncall_0\nf\n{}<|end|>"
                + "<|output|> think\nR-2<|end|>",
            ),
            id="tool-call-markers-survive-for-the-tool-parser",
        ),
    ],
)
def test_extract_reasoning(
    reasoning_parser,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    trace: str,
    expected: tuple[str | None, str | None],
) -> None:
    # vLLM detokenizes the output with the special tokens kept.
    model_output = fake_v5e_tokenizer.decode(fake_v5e_tokenizer.encode(trace))

    assert reasoning_parser.extract_reasoning(model_output, request=None) == expected


def test_adjust_request_keeps_special_tokens(reasoning_parser) -> None:
    request = ChatCompletionRequest(model="llm-jp-chat-v5e", messages=[])

    assert reasoning_parser.adjust_request(request).skip_special_tokens is False


@pytest.mark.parametrize(
    ("trace", "expected"),
    [
        pytest.param(
            V5E_PROMPT, False, id="prompt-with-history-does-not-end-reasoning"
        ),
        pytest.param(
            "<|output|>think\nReasoning<|end|><|output|>answer\nC",
            True,
            id="open-answer-ends-reasoning",
        ),
        pytest.param(
            "<|output|>answer\nC",
            True,
            id="answer-without-think-ends-reasoning",
        ),
        pytest.param(
            "<|output|>think\nReasoning<|end|><|output|>tool\ncall_0",
            True,
            id="open-tool-call-ends-reasoning",
        ),
        pytest.param(
            "<|output|>think\nReasoning<|end|><|output|>answer",
            False,
            id="incomplete-kind-line-does-not-end-reasoning",
        ),
        pytest.param(
            "<|output|>think\nReasoning",
            False,
            id="think-only",
        ),
    ],
)
def test_is_reasoning_end(
    reasoning_parser,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    trace: str,
    expected: bool,
) -> None:
    assert (
        reasoning_parser.is_reasoning_end(fake_v5e_tokenizer.encode(trace)) is expected
    )


def test_is_reasoning_end_streaming_for_structured_output_engines(
    reasoning_parser, fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer
) -> None:
    prompt_ids = fake_v5e_tokenizer.encode(V5E_PROMPT)
    generated_ids = fake_v5e_tokenizer.encode(
        "<|output|>think\nNew reasoning<|end|><|output|>answer\nNew answer"
    )

    # Structured-output engines pass all_token_ids (prompt included) and
    # the step's delta as a plain iterator, without ever streaming.
    results = [
        reasoning_parser.is_reasoning_end_streaming(
            prompt_ids + generated_ids[:step],
            iter(generated_ids[step - 1 : step]),
        )
        for step in range(1, len(generated_ids) + 1)
    ]

    # The completed answer of the previous turn must not end the new
    # turn's reasoning early; the new answer's kind line does.
    flip = generated_ids.index(1538) + 1  # the "\n" after "answer"
    assert results == [step >= flip for step in range(len(generated_ids))]


def test_chat_streaming_keeps_answers_and_hands_over_at_a_tool(
    reasoning_parser, fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer
) -> None:
    token_ids = fake_v5e_tokenizer.encode(
        "<|output|>think\nReasoning<|end|><|output|>answer\nPreamble<|end|>"
        + "<|output|>tool\ncall_0\nf\n{}<|end|><|return|>"
    )
    # The switch comes with the "\n" that completes the call's name line.
    header_end = len(token_ids) - 5

    ends = []
    deltas = []
    for step in range(1, len(token_ids) + 1):
        deltas.append(
            reasoning_parser.extract_reasoning_streaming(
                "",
                "",
                "",
                token_ids[: step - 1],
                token_ids[:step],
                token_ids[step - 1 : step],
            )
        )
        ends.append(
            reasoning_parser.is_reasoning_end_streaming(
                token_ids[:step], token_ids[step - 1 : step]
            )
        )
        if ends[-1]:
            break

    # The answer stays with the reasoning parser (vLLM would pass raw
    # text through after the switch); the switch waits for a valid call.
    assert fake_v5e_tokenizer.decode(token_ids[header_end - 1 :]) == (
        "f\n{}<|end|><|return|>"
    )
    assert joined(deltas) == ("Reasoning", "Preamble")
    assert len(ends) == header_end + 1 and ends[-1] and not any(ends[:-1])
    handover = reasoning_parser.extract_content_ids(token_ids[header_end:][:1])
    assert isinstance(handover, ToolHandover)
    assert fake_v5e_tokenizer.decode(handover) == "<|output|> tool\ncall_0\nf\n"


@pytest.mark.parametrize("split", [5, 12, 15])
def test_handover_carries_the_switching_steps_text(
    reasoning_parser,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    split: int,
) -> None:
    token_ids = fake_v5e_tokenizer.encode(
        "<|output|>answer\nPreamble text<|end|>"
        + "<|output|>tool\ncall_0\nf\n{}<|end|><|return|>"
    )
    first = reasoning_parser.extract_reasoning_streaming(
        "", "", "", [], token_ids[:split], token_ids[:split]
    )
    assert not reasoning_parser.is_reasoning_end_streaming(
        token_ids[:split], token_ids[:split]
    )

    # One step delivers the rest of the answer and the whole call.
    second = reasoning_parser.extract_reasoning_streaming(
        "", "", "", token_ids[:split], token_ids, token_ids[split:]
    )
    assert reasoning_parser.is_reasoning_end_streaming(token_ids, token_ids[split:])

    # vLLM discards the content of the switching step's delta; the
    # handover hands it to the tool parser.
    handover = reasoning_parser.extract_content_ids(token_ids[split:])
    assert isinstance(handover, ToolHandover)
    assert first is not None and second is not None
    assert first.content + second.content == "Preamble text"
    assert (handover.content, handover.content_seen) == (second.content, True)
    assert fake_v5e_tokenizer.decode(handover).startswith("<|output|> tool\n")


def test_streaming_treats_marker_lookalike_text_as_body(
    reasoning_parser, fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer
) -> None:
    # "<|end|>" spelled out as ordinary text tokens must not end the
    # message; only the dedicated special token id does.
    token_ids = (
        [9]
        + fake_v5e_tokenizer.encode_text("think\nquote <|end|><|output|>answer\nX")
        + [10, 9]
        + fake_v5e_tokenizer.encode_text("answer\nThe <|return|> token")
        + [10, 12]
    )

    deltas = stream_deltas(reasoning_parser, token_ids)

    assert joined(deltas) == (
        "quote <|end|><|output|>answer\nX",
        "The <|return|> token",
    )


def test_streaming_withholds_split_multibyte_characters(
    reasoning_parser, fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer
) -> None:
    # Premise: the ids are the byte tokens of "あ", and like real
    # byte-fallback a run decodes as one unit — partial runs are U+FFFD.
    assert fake_v5e_tokenizer.decode(list(MULTIBYTE_CHAR_IDS)) == "あ"
    assert fake_v5e_tokenizer.decode(list(MULTIBYTE_CHAR_IDS[:2])) == "��"

    token_ids = (
        fake_v5e_tokenizer.encode("<|output|>think\nR") + list(MULTIBYTE_CHAR_IDS) * 3
    )

    deltas = stream_deltas(reasoning_parser, token_ids)

    # Bytes of an incomplete character produce no delta; each character
    # arrives whole even when byte runs cross the decode boundary.
    reasonings = [d.reasoning for d in deltas if d is not None]
    assert reasonings[-4:] == ["R", "あ", "あ", "あ"]


TRACES = [
    "<|output|>think\nStep 1\nStep 2<|end|><|output|>answer\n The answer<|end|>"
    + "<|return|>",
    "<|output|>answer\nNo reasoning<|end|><|return|>",
    "<|output|>think\nR-1<|end|><|output|>answer\nC-1<|end|>"
    + "<|output|>think\n<|end|><|output|>think\nR-2<|end|>"
    + "<|output|>answer\nC-2<|end|><|return|>",
    "<|output|>think\nTruncated <|end|><|output|>answer\nmid-sen",
    "<|output|>answer\nA<|end|>"
    + '<|output|>tool\nget_weather\n{"city": "Tokyo"}<|end|><|return|>',
]


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5])
@pytest.mark.parametrize("trace", TRACES)
def test_streaming_matches_non_streaming(
    reasoning_parser,
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    trace: str,
    chunk_size: int,
) -> None:
    token_ids = fake_v5e_tokenizer.encode(trace)
    # vLLM's output text leaves out the stop token.
    text_ids = token_ids[:-1] if token_ids[-1] == 12 else token_ids
    expected = reasoning_parser.extract_reasoning(
        fake_v5e_tokenizer.decode(text_ids), request=None
    )

    deltas = stream_deltas(
        LlmJpChatV5eReasoningParser(fake_v5e_tokenizer), token_ids, chunk_size
    )

    assert tuple(text or None for text in joined(deltas)) == expected


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("trace", TRACES)
def test_vllm_parser_streams_clean_content(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer, trace: str, chunk_size: int
) -> None:
    request = ChatCompletionRequest(model="llm-jp-chat-v5e", messages=[])

    (reasoning, content, tool_calls), deltas = run_vllm_parser(
        fake_v5e_tokenizer, request, fake_v5e_tokenizer.encode(trace), chunk_size
    )

    # Without a tool parser, vLLM passes raw text through once reasoning
    # ends; no marker may leak into the streamed content.
    assert tuple(text or None for text in joined(deltas)) == (reasoning, content)
    assert "<|" not in (content or "")
    assert not tool_calls
