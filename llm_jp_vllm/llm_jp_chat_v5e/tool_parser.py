# vLLM Tool parser implementation for the llm-jp-chat-v5e format.
# A tool message's body is "{id}\n{function name}\n{JSON object arguments}";
# one output run may hold several calls.

import json
from collections.abc import Sequence

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers import ToolParser, ToolParserManager

from llm_jp_vllm.llm_jp_chat_v5e.chat_format import (
    OUTPUT,
    RETURN,
    OutputStreamParser,
    SpecialTokenIds,
    StreamedToolCall,
    ToolHandover,
    iter_text_messages,
    route_text_messages,
)

logger = init_logger(__name__)

# Serving layers without this attribute do not route named/required
# tool_choice through the parser.
_HONORS_REQUIRED_AND_NAMED = hasattr(ToolParser, "supports_required_and_named")


@ToolParserManager.register_module(["llm_jp_chat_v5e"])  # type: ignore[arg-type]
class LlmJpChatV5eToolParser(ToolParser):
    """Tool parser for llm-jp-chat-v5e.

    Call ids are the ones the model wrote. A call without an id (or
    without a function name) is invalid output and no id is invented for
    it: its body is returned as content, or dropped when the message was
    cut off before <|end|>. Arguments that are not valid JSON pass
    through unchanged.
    """

    # llm-jp-chat-v5e models cannot emit the bare JSON that the standard
    # required/named tool_choice handling expects; route those requests
    # through this parser like "auto".
    supports_required_and_named = False

    def __init__(self, tokenizer: TokenizerLike, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)

        self._special = SpecialTokenIds.from_vocab(self.vocab)
        self._return_id: int = self.vocab[RETURN]
        self._stream = OutputStreamParser(
            self.model_tokenizer, self._special, stop_at_tool=False
        )

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        # Only Chat Completions requests carry the fields adjusted below
        # (ResponsesRequest has no stop_token_ids).
        if (
            not isinstance(request, ChatCompletionRequest)
            or not request.tools
            or request.tool_choice == "none"
        ):
            return super().adjust_request(request)

        # Skip the base implementation for required/named tool_choice: its
        # bare-JSON structured outputs conflict with the message syntax.
        if request.tool_choice in ("auto", None):
            adjusted = super().adjust_request(request)
            if not isinstance(adjusted, ChatCompletionRequest):
                return adjusted
            request = adjusted
        elif not _HONORS_REQUIRED_AND_NAMED:
            # Serving would return the raw output as the tool arguments;
            # fail fast.
            raise ValueError(
                f"tool_choice={request.tool_choice!r} is not supported by the "
                "llm_jp_chat_v5e tool parser on this vLLM version"
            )

        request.skip_special_tokens = False

        # <|return|> closes every output run, including one that ends
        # with tool calls. It is normally in the model's generation
        # config; adding it keeps tool-call runs stopping without it.
        request.stop_token_ids = sorted(
            set(request.stop_token_ids or []) | {self._return_id}
        )
        return request

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        try:
            if OUTPUT not in model_output:
                # adjust_request keeps the special tokens, so text without
                # any output message is a plain answer.
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )
            # The output text is lexed directly; re-encoding it would turn
            # marker strings in bodies into special tokens anyway.
            output = route_text_messages(iter_text_messages(model_output))
            tool_calls = [
                ToolCall(
                    id=header.id,
                    type="function",
                    function=FunctionCall(
                        name=header.name,
                        arguments=self._normalize_arguments(arguments),
                    ),
                )
                for header, arguments in output.calls
            ]
            return ExtractedToolCallInformation(
                tools_called=bool(tool_calls),
                tool_calls=tool_calls,
                # Messages are joined by newlines like the reasoning parser.
                content="\n".join(output.content) or None,
            )
        except Exception:
            logger.exception("Failed to extract tool calls.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        # Token ids, not text: a body may spell out a marker as text, and
        # the <|return|> stop token never appears in the text deltas.
        try:
            if not previous_token_ids:
                self._reset_streaming_state(current_token_ids)

            reasoning_delta, content_delta = self._stream.advance(
                len(previous_token_ids), current_token_ids
            )
            tool_deltas = [
                delta
                for index, call in enumerate(self._stream.calls)
                for delta in self._tool_deltas_for(index, call)
            ]

            if not tool_deltas and not content_delta and not reasoning_delta:
                return None
            return DeltaMessage(
                content=content_delta or None,
                reasoning=reasoning_delta or None,
                tool_calls=tool_deltas,
            )
        except Exception:
            logger.exception("Error in streaming tool call extraction.")
            return None

    def _tool_deltas_for(
        self, index: int, call: StreamedToolCall
    ) -> list[DeltaToolCall]:
        """Emit the unsent portion of one tool call and update the state."""
        deltas: list[DeltaToolCall] = []

        if index == len(self.prev_tool_call_arr):
            # id/type/name go out exactly once; the state entries must be
            # registered in the same step (the serving layer indexes
            # streamed_args_for_tool as soon as a call appears).
            self.prev_tool_call_arr.append({"name": call.name, "arguments": ""})
            self.streamed_args_for_tool.append("")
            deltas.append(
                DeltaToolCall(
                    index=index,
                    id=call.id,
                    type="function",
                    function=DeltaFunctionCall(name=call.name),
                )
            )

        args_delta = call.arguments[len(self.streamed_args_for_tool[index]) :]
        if args_delta:
            deltas.append(
                DeltaToolCall(
                    index=index,
                    function=DeltaFunctionCall(arguments=args_delta),
                )
            )
            self.streamed_args_for_tool[index] = call.arguments

        # The serving layer flushes prev_tool_call_arr[i]["arguments"]
        # minus streamed_args_for_tool[i] at end of stream.
        self.prev_tool_call_arr[index]["arguments"] = call.arguments or "{}"
        return deltas

    def _reset_streaming_state(self, current_token_ids: Sequence[int]) -> None:
        self.prev_tool_call_arr: list[dict[str, str]] = []
        self.streamed_args_for_tool: list[str] = []
        # After the reasoning parser's handover the ids start at the first
        # tool message and carry the text of the switching step.
        handover = (
            current_token_ids if isinstance(current_token_ids, ToolHandover) else None
        )
        self._stream = OutputStreamParser(
            self.model_tokenizer,
            self._special,
            stop_at_tool=False,
            handover=handover,
        )

    def _normalize_arguments(self, raw: str) -> str:
        # Invalid JSON passes through unchanged; downstream evaluators
        # decide how to treat it.
        text = raw.strip()
        if not text:
            # Clients json.loads() the arguments even for parameterless
            # calls.
            return "{}"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Tool call arguments are not valid JSON: %r", text)
            return text
        return json.dumps(parsed, ensure_ascii=False)
