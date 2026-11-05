import pytest

from conftest import FakeLlmJpChatV5eTokenizer

pytest.importorskip("vllm")

from llm_jp_vllm.llm_jp_chat_v5e.chat_format import (  # noqa: E402
    MessageKind,
    OutputStreamParser,
    SpecialTokenIds,
    StreamedToolCall,
    TextMessage,
    iter_output_kinds,
    iter_text_messages,
    split_tool_call,
)


def make_stream(
    tokenizer: FakeLlmJpChatV5eTokenizer, stop_at_tool: bool = False
) -> OutputStreamParser:
    return OutputStreamParser(
        tokenizer,
        SpecialTokenIds.from_vocab(tokenizer.get_vocab()),
        stop_at_tool=stop_at_tool,
    )


def test_tokenizer_premise(fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer) -> None:
    # Like the real tokenizer, the decoded text puts a space between a
    # special token and the kind; decoding from the kind on does not.
    token_ids = fake_v5e_tokenizer.encode("<|output|>think\nA B<|end|>")

    assert token_ids[:2] == [9, 924]
    assert fake_v5e_tokenizer.decode(token_ids) == "<|output|> think\nA B<|end|>"
    assert fake_v5e_tokenizer.decode(token_ids[1:-1]) == "think\nA B"


def test_iter_text_messages(fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer) -> None:
    text = fake_v5e_tokenizer.decode(
        fake_v5e_tokenizer.encode(
            "<|output|>think\nReasoning<|end|>"
            + "<|output|>answer\nLine 1\n\nLine 2<|end|>"
            + '<|output|>tool\ncall_0\nget_weather\n{"city": "Tokyo"}<|end|>'
        )
    )

    assert list(iter_text_messages(text)) == [
        TextMessage(kind="think", body="Reasoning", start_offset=0, ended=True),
        TextMessage(
            kind="answer",
            body="Line 1\n\nLine 2",
            start_offset=text.index("<|output|> answer"),
            ended=True,
        ),
        TextMessage(
            kind="tool",
            body='call_0\nget_weather\n{"city": "Tokyo"}',
            start_offset=text.index("<|output|> tool"),
            ended=True,
        ),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "<|output|>answer\nA<|output|>answer\nB",
            [("answer", "A", False), ("answer", "B", False)],
            id="output-marker-cuts-off-the-open-message",
        ),
        pytest.param(
            "junk<|end|><|output|>answer\nA<|end|>junk",
            [("answer", "A", True)],
            id="text-and-stray-end-outside-messages-are-dropped",
        ),
        pytest.param(
            "<|output|>answer\nA<|input|>user\nB<|end|><|output|>answer\nC<|end|>",
            [("answer", "A", False), ("answer", "C", True)],
            id="input-message-is-skipped",
        ),
        pytest.param(
            "<|output|>answer\nA<|end|><|return|><|output|>answer\nB<|end|>",
            [("answer", "A", True)],
            id="nothing-after-return-is-read",
        ),
        pytest.param(
            "<|output|>answer<|end|><|output|>answ",
            [],
            id="message-without-kind-newline-is-dropped",
        ),
    ],
)
def test_iter_text_messages_rules(
    text: str, expected: list[tuple[str, str, bool]]
) -> None:
    assert [
        (message.kind, message.body, message.ended)
        for message in iter_text_messages(text)
    ] == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            'call_0\nget_weather\n{"city": "Tokyo"}',
            ("call_0", "get_weather", '{"city": "Tokyo"}'),
            id="valid",
        ),
        pytest.param(
            'call_0\nget_weather\n{\n  "city": "Tokyo"\n}',
            ("call_0", "get_weather", '{\n  "city": "Tokyo"\n}'),
            id="multi-line-arguments",
        ),
        pytest.param(
            'get_weather\n{"city": "Tokyo"}',
            None,
            id="missing-id",
        ),
        pytest.param(
            'get_weather\n{\n  "city": "Tokyo"\n}',
            None,
            id="missing-id-with-multi-line-arguments",
        ),
        pytest.param(
            '\nget_weather\n{"city": "Tokyo"}',
            None,
            id="empty-id",
        ),
        pytest.param(
            'call_0\n\n{"city": "Tokyo"}',
            None,
            id="empty-name",
        ),
    ],
)
def test_split_tool_call(body: str, expected: tuple[str, str, str] | None) -> None:
    call = split_tool_call(body)

    if expected is None:
        assert call is None
    else:
        assert call is not None
        header, arguments = call
        assert (header.id, header.name, arguments) == expected


def test_stream_treats_special_token_lookalikes_as_body_text(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
) -> None:
    # Bodies are encoded as text only, so the marker strings in them are
    # ordinary tokens; the reserved special token id 11 is body text too.
    body = "Use <|end|> or <|return|> and <|output|>tool\nx"
    token_ids = [9] + fake_v5e_tokenizer.encode_text(f"answer\n{body}") + [11, 10, 12]
    stream = make_stream(fake_v5e_tokenizer)

    reasoning, content = stream.advance(0, token_ids)

    assert (reasoning, content) == ("", body + "<|reserved_344|>")
    assert stream.calls == []


def test_stream_keeps_body_spaces_and_strips_the_kind(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
) -> None:
    token_ids = fake_v5e_tokenizer.encode(
        "<|output|>think\n R <|end|><|output|>answer\n  two spaces<|end|>"
    )
    stream = make_stream(fake_v5e_tokenizer)

    reasonings, contents = zip(
        *(
            stream.advance(step - 1, token_ids[:step])
            for step in range(1, len(token_ids) + 1)
        )
    )

    assert "".join(reasonings) == " R "
    assert "".join(contents) == "  two spaces"


def test_stream_stops_at_the_first_valid_tool_call(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
) -> None:
    trace = (
        "<|output|>answer\nPreamble<|end|>"
        + "<|output|>tool\nf\n{}<|end|>"
        + "<|output|>tool\ncall_0\nf\n{}<|end|>"
        + "<|output|>answer\nAfter<|end|>"
    )
    token_ids = fake_v5e_tokenizer.encode(trace)
    stream = make_stream(fake_v5e_tokenizer, stop_at_tool=True)

    reasoning, content = stream.advance(0, token_ids)

    # The call without an id is content; the valid call is handed over.
    assert (reasoning, content) == ("", "Preamble\nf\n{}")
    valid_call = [i for i, t in enumerate(token_ids) if t == 5306][1] - 1
    assert stream.tool_start == valid_call
    handover = stream.handover("", "")
    assert fake_v5e_tokenizer.decode(handover).startswith("<|output|> tool\ncall_0")
    assert handover.content_seen is True


def test_stream_reconstructs_tool_calls(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
) -> None:
    token_ids = fake_v5e_tokenizer.encode(
        '<|output|>tool\ncall_0\nget_weather\n{"city": "Tokyo"}<|end|>'
        + "<|output|>tool\ncall_1\nget_time\n<|end|><|return|>"
    )
    stream = make_stream(fake_v5e_tokenizer)

    stream.advance(0, token_ids)

    assert stream.calls == [
        StreamedToolCall("call_0", "get_weather", '{"city": "Tokyo"}'),
        StreamedToolCall("call_1", "get_time", "{}"),
    ]


@pytest.mark.parametrize(
    ("trace", "expected"),
    [
        pytest.param(
            "<|startoftext|><|input|>user\nHi<|end|>"
            + "<|input|>effort\nlow<|end|><|return|>"
            + "<|output|>answer\nOld answer<|end|><|return|>"
            + "<|input|>user\nAgain<|end|><|input|>effort\nhigh<|end|><|return|>",
            [],
            id="prompt-ends-with-an-input-run",
        ),
        pytest.param(
            "<|output|>think\nR<|end|><|output|>answer\nC",
            [MessageKind.REASONING, MessageKind.CONTENT],
            id="open-answer",
        ),
        pytest.param(
            "<|output|>think\nR<|end|><|output|>tool\nC<|end|><|return|>",
            [MessageKind.REASONING, MessageKind.TOOL_CALL],
            id="completed-output-run",
        ),
        pytest.param(
            "<|output|>think\nR<|end|><|output|>answer",
            [MessageKind.REASONING],
            id="kind-line-without-newline-is-not-yet-a-message",
        ),
    ],
)
def test_iter_output_kinds_reads_the_last_run(
    fake_v5e_tokenizer: FakeLlmJpChatV5eTokenizer,
    trace: str,
    expected: list[MessageKind],
) -> None:
    kinds = iter_output_kinds(
        fake_v5e_tokenizer,
        SpecialTokenIds.from_vocab(fake_v5e_tokenizer.get_vocab()),
        fake_v5e_tokenizer.encode(trace),
    )

    assert [kind for _, kind in kinds] == expected
