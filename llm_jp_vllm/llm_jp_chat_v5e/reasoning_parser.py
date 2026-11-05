# vLLM Reasoning parser implementation for the llm-jp-chat-v5e format.
# think messages are the reasoning and answer messages the content.

from collections.abc import Iterable, Sequence

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.reasoning.abs_reasoning_parsers import (
    ReasoningParser,
    ReasoningParserManager,
)
from vllm.tokenizers import TokenizerLike

from llm_jp_vllm.llm_jp_chat_v5e.chat_format import (
    OUTPUT,
    MessageKind,
    OutputStreamParser,
    SpecialTokenIds,
    classify_kind,
    iter_output_kinds,
    iter_text_messages,
    route_text_messages,
    split_tool_call,
)

# Tail window of the stateless streaming boundary check. It must cover
# the boundary message's <|output|> and kind line: "<|output|>",
# "answer" and "\n" are 3 tokens with the llm-jp-chat-v5e tokenizer, so
# 16 leaves room for kinds that split into several tokens.
_BOUNDARY_WINDOW = 16


@ReasoningParserManager.register_module(["llm_jp_chat_v5e"])  # type: ignore[arg-type]
class LlmJpChatV5eReasoningParser(ReasoningParser):
    """Reasoning parser for llm-jp-chat-v5e.

    Unlike reasoning formats with a single end marker, an output run may
    interleave think, answer and tool messages, and every message ends
    with <|end|>. When vLLM's chat streaming switches out of the
    reasoning phase it passes the raw text through unless a tool parser
    takes over, so this parser keeps emitting answers itself and hands
    over only at the first valid tool call (see is_reasoning_end_streaming).
    """

    def __init__(self, tokenizer: TokenizerLike, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)

        self._special = SpecialTokenIds.from_vocab(self.vocab)
        # The serving layer never passes the full generated stream to
        # extract_content_ids (only the step's delta), so the output is
        # tracked on this stream advanced in extract_reasoning_streaming.
        self._stream = OutputStreamParser(
            self.model_tokenizer, self._special, stop_at_tool=True
        )
        # Text returned by the latest extract_reasoning_streaming call.
        self._step_output: tuple[str, str] = ("", "")

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        # Marker-based extraction needs the special tokens kept in the
        # output text.
        request.skip_special_tokens = False
        return super().adjust_request(request)

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        # True once the last run has an output message other than think
        # whose kind line is complete: the point from which structured
        # output applies. A prompt ends with an input run, and completed
        # messages of earlier turns are in earlier runs.
        return any(
            kind is not MessageKind.REASONING
            for _, kind in iter_output_kinds(
                self.model_tokenizer, self._special, input_ids
            )
        )

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        if self._stream.consumed and self._stream.consumed == len(input_ids):
            # Chat streaming: extract_reasoning_streaming has just consumed
            # input_ids. Answers are emitted by this parser; returning True
            # at one would make vLLM pass the remaining raw text (markers
            # included) through as content when no tool parser runs. Only
            # a valid tool call needs the tool parser.
            return self._stream.tool_start is not None
        # Structured-output engines call this with all_token_ids (prompt
        # included) and latch the first True themselves, so only a
        # boundary completed around this step's delta must be visible. A
        # bounded tail keeps the check O(delta).
        delta_len = sum(1 for _ in delta_ids)
        return self.is_reasoning_end(input_ids[-(delta_len + _BOUNDARY_WINDOW) :])

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        # The ids the tool parser needs: everything from the first valid
        # tool call on.
        if self._stream.tool_start is not None:
            # input_ids is the step's delta; use the streaming state.
            return self._stream.handover(*self._step_output)
        scan = OutputStreamParser(
            self.model_tokenizer, self._special, stop_at_tool=True
        )
        scan.advance(0, input_ids)
        if scan.tool_start is None:
            return []
        return list(input_ids[scan.tool_start :])

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        if OUTPUT not in model_output:
            # adjust_request keeps the special tokens, so text without any
            # output message is a plain answer.
            return None, model_output

        # The output text is lexed directly; re-encoding it would turn
        # marker strings in bodies into special tokens anyway.
        messages = list(iter_text_messages(model_output))
        kinds = [classify_kind(message.kind) for message in messages]
        if any(
            kind is MessageKind.TOOL_CALL and split_tool_call(message.body)
            for message, kind in zip(messages, kinds)
        ):
            # The tool parser re-parses this text and needs the raw
            # markers: hand over from the first message that is not think.
            # Only with a valid call: vLLM returns the handed-over text
            # unchanged when the tool parser finds no call.
            reasoning = "\n".join(
                message.body
                for message, kind in zip(messages, kinds)
                if kind is MessageKind.REASONING and message.body
            )
            offset = next(
                message.start_offset
                for message, kind in zip(messages, kinds)
                if kind is not MessageKind.REASONING
            )
            return reasoning or None, model_output[offset:]
        output = route_text_messages(messages)
        return "\n".join(output.reasoning) or None, "\n".join(output.content) or None

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        # Token ids, not text: a body may spell out a marker as text. A
        # fresh stream reusing this instance shows up as a mismatched
        # previous length, which makes advance() rebuild from scratch.
        reasoning_delta, content_delta = self._stream.advance(
            len(previous_token_ids), current_token_ids
        )
        self._step_output = (reasoning_delta, content_delta)

        if not reasoning_delta and not content_delta:
            return None
        return DeltaMessage(
            reasoning=reasoning_delta or None,
            content=content_delta or None,
        )
