# Message parser for the llm-jp-chat-v5e format.
#
# The model writes one output run per turn: output messages closed by
# <|return|>, e.g.
#
#     <|output|>think\n{reasoning}<|end|>
#     <|output|>answer\n{answer}<|end|>
#     <|output|>tool\n{id}\n{name}\n{arguments}<|end|>
#     <|return|>
#
# A message starts at <|output|>, its kind is the text up to the first
# newline and its body runs up to <|end|>. Special tokens are syntax: a
# body that spells out "<|end|>" as text is still body text when the
# output is parsed on token ids.

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike

logger = init_logger(__name__)

OUTPUT = "<|output|>"
INPUT = "<|input|>"
END = "<|end|>"
RETURN = "<|return|>"
END_OF_TEXT = "<|endoftext|>"


class MessageKind(Enum):
    """Role of an output message in an OpenAI-compatible response."""

    REASONING = 1
    CONTENT = 2
    TOOL_CALL = 3


_KINDS: dict[str, MessageKind] = {
    "think": MessageKind.REASONING,
    "answer": MessageKind.CONTENT,
    "tool": MessageKind.TOOL_CALL,
}


def classify_kind(kind: str) -> MessageKind:
    """Classify a message kind.

    Kinds other than think / answer / tool are invalid output; they are
    kept as content rather than dropped, so that a degraded answer stays
    visible.
    """
    return _KINDS.get(kind, MessageKind.CONTENT)


def is_known_kind(kind: str) -> bool:
    return kind in _KINDS


@dataclass(frozen=True)
class SpecialTokenIds:
    """Ids of the structural special tokens."""

    output: int
    input: int
    end: int
    # <|return|> closes the output run; <|endoftext|> is the other stop
    # token. Nothing after either belongs to the response.
    stops: frozenset[int]

    @classmethod
    def from_vocab(cls, vocab: Mapping[str, int]) -> "SpecialTokenIds":
        return cls(
            output=vocab[OUTPUT],
            input=vocab[INPUT],
            end=vocab[END],
            stops=frozenset({vocab[RETURN], vocab[END_OF_TEXT]}),
        )

    @property
    def markers(self) -> frozenset[int]:
        return self.stops | {self.output, self.input, self.end}


@dataclass(frozen=True)
class ToolCallHeader:
    """The id and function name lines of a tool call body."""

    id: str
    name: str


def parse_tool_call_header(id_line: str, name_line: str) -> ToolCallHeader | None:
    """Validate the first two lines of a tool call body.

    The id is required and never invented: a call without one is invalid
    output. A name line starting with "{" is the first line of the
    arguments of a call whose id line is missing.
    """
    name = name_line.strip()
    if not id_line or not name or name.startswith("{"):
        return None
    return ToolCallHeader(id=id_line, name=name)


def split_tool_call(body: str) -> tuple[ToolCallHeader, str] | None:
    """Split a tool call body "{id}\\n{name}\\n{arguments}" into its header
    and raw arguments, or return None when it is not a valid call."""
    parts = body.split("\n", 2)
    if len(parts) < 3:
        return None
    header = parse_tool_call_header(parts[0], parts[1])
    return None if header is None else (header, parts[2])


@dataclass(frozen=True)
class TextMessage:
    """An output message lexed from decoded output text."""

    kind: str
    body: str
    start_offset: int  # Character offset of the message's <|output|>.
    ended: bool  # Closed by <|end|> rather than cut off.


_MARKER_RE = re.compile(r"<\|(?:output|input|end|return|endoftext)\|>")


def iter_text_messages(text: str) -> Iterator[TextMessage]:
    """Lex decoded model output into output messages.

    Applies the rules of ``OutputStreamParser`` to the marker strings:
    <|output|>, <|input|>, <|return|>, <|endoftext|> or the end of the
    text cut off an open message, nothing after <|return|> or
    <|endoftext|> is read, text outside output messages is dropped, and
    a message whose kind line never reaches its newline is dropped.

    Decoded text cannot tell a special token from the same string written
    as text, so a body that spells out a marker is split there; only
    parsing on token ids avoids this.
    """
    start: int | None = None
    body_start = 0
    for match in _MARKER_RE.finditer(text):
        marker = match.group()
        if start is not None:
            message = _text_message(
                text[body_start : match.start()], start, ended=marker == END
            )
            if message is not None:
                yield message
            start = None
        if marker in (RETURN, END_OF_TEXT):
            return
        if marker == OUTPUT:
            start = match.start()
            body_start = match.end()
        # <|input|> opens a message the model is not supposed to write; its
        # text lies outside output messages and is dropped.

    if start is not None:
        message = _text_message(text[body_start:], start, ended=False)
        if message is not None:
            yield message


def _text_message(text: str, start: int, ended: bool) -> TextMessage | None:
    kind, newline, body = text.partition("\n")
    if not newline:
        return None
    # The decoded kind may carry a leading space: the tokenizer's
    # normalizer prepends one to text that follows a special token.
    return TextMessage(kind=kind.strip(), body=body, start_offset=start, ended=ended)


@dataclass
class TextOutput:
    """Output messages of decoded text, routed like ``OutputStreamParser``
    routes a stream."""

    reasoning: list[str] = field(default_factory=list)
    content: list[str] = field(default_factory=list)
    calls: list[tuple[ToolCallHeader, str]] = field(default_factory=list)


def route_text_messages(messages: Iterable[TextMessage]) -> TextOutput:
    """Route lexed messages: think bodies to reasoning, answer bodies to
    content and valid tool calls to calls. An invalid tool call's body is
    content when its message was closed by <|end|> and is dropped when it
    was cut off. Empty bodies are skipped."""
    output = TextOutput()
    for message in messages:
        if not is_known_kind(message.kind):
            logger.warning(
                "Unsupported output message kind %r; kept as content.", message.kind
            )
        kind = classify_kind(message.kind)
        if kind is MessageKind.TOOL_CALL:
            call = split_tool_call(message.body)
            if call is not None:
                output.calls.append(call)
            elif message.ended:
                logger.warning(
                    "Tool call without an id or a name; returned as content: %r",
                    message.body,
                )
                if message.body:
                    output.content.append(message.body)
            else:
                logger.warning(
                    "Cut-off tool call without an id or a name; dropped: %r",
                    message.body,
                )
        elif message.body:
            if kind is MessageKind.REASONING:
                output.reasoning.append(message.body)
            else:
                output.content.append(message.body)
    return output


def _last_run(special: SpecialTokenIds, ids: Sequence[int]) -> tuple[int, int]:
    """Bounds of the last run in ``ids``: after the last stop token, or the
    run that a trailing stop token closes."""
    end = len(ids)
    if end and ids[end - 1] in special.stops:
        end -= 1
    start = end
    while start > 0 and ids[start - 1] not in special.stops:
        start -= 1
    return start, end


def iter_output_kinds(
    tokenizer: TokenizerLike, special: SpecialTokenIds, ids: Sequence[int]
) -> Iterator[tuple[int, MessageKind]]:
    """Yield (position, kind) for the output messages of the last run in
    ``ids`` whose kind line is complete.

    Only the last run counts, so completed messages of earlier turns in a
    multi-turn prompt are ignored. Only kind lines are decoded.
    """
    markers = special.markers
    position, end = _last_run(special, ids)
    while position < end:
        if ids[position] != special.output:
            position += 1
            continue
        cursor = position + 1
        while cursor < end and ids[cursor] not in markers:
            # "\n" is a single byte, so a token that contains it decodes
            # to text that contains it even on its own.
            if "\n" in tokenizer.decode([ids[cursor]]):
                kind_line = tokenizer.decode(list(ids[position + 1 : cursor + 1]))
                yield position, classify_kind(kind_line.partition("\n")[0].strip())
                break
            cursor += 1
        position = max(cursor, position + 1)


@dataclass
class StreamedToolCall:
    """A tool call reconstructed from the stream so far."""

    id: str
    name: str
    arguments: str = ""


class ToolHandover(list[int]):
    """Token ids that the reasoning parser hands over to the tool parser:
    the output from the first valid tool call's <|output|> on.

    vLLM replaces the reasoning parser's delta of the step that switches
    to the tool parser with the tool parser's delta, so the text that the
    reasoning parser produced in that step travels here and the tool
    parser emits it first. The flags tell whether reasoning / content
    was already emitted, for the newlines that join messages.
    """

    def __init__(
        self,
        ids: Sequence[int],
        *,
        reasoning: str,
        content: str,
        reasoning_seen: bool,
        content_seen: bool,
    ):
        super().__init__(ids)
        self.reasoning = reasoning
        self.content = content
        self.reasoning_seen = reasoning_seen
        self.content_seen = content_seen


@dataclass
class _OpenMessage:
    """An output message being streamed."""

    start: int  # Stream position of the message's <|output|>.
    ids: list[int] = field(default_factory=list)
    # Incremental-decode window over ``ids`` (see OutputStreamParser).
    prefix_offset: int = 0
    read_offset: int = 0
    prefix_text: str = ""
    # Decoded text until the kind line is complete.
    kind_line: str = ""
    kind: MessageKind | None = None
    # Whether reasoning / content text was emitted for this message.
    emitted: bool = False
    # TOOL_CALL: body text held back until the call is validated, and the
    # call's index in OutputStreamParser.calls once it is valid.
    held: str = ""
    call_index: int | None = None
    invalid: bool = False


class OutputStreamParser:
    """Streaming parser of an output run on token ids.

    Routes think bodies to reasoning, answer bodies to content and tool
    bodies to ``calls``; messages of one kind are joined by newlines.
    Body text is decoded incrementally with the two-offset scheme of
    vLLM's incremental detokenization: the decode window always starts
    where a previous clean decode ended, so byte-fallback runs are never
    split, and a delta ending in U+FFFD (a partially decoded multi-byte
    character) is withheld until it completes.

    A tool call is emitted once its id and name lines are complete and
    valid. A call without an id or a name is invalid output: its body
    becomes content when the message is closed by <|end|> and is dropped
    when the message is cut off, which matches ``iter_text_messages``.

    ``tool_start`` is the stream position of the <|output|> of the first
    valid tool call, known once its id and name lines are complete. With
    ``stop_at_tool`` the parser stops there, for the reasoning parser's
    handover to the tool parser; invalid calls before it are content.

    Re-parsing the cumulative sequence every step would be O(N^2) over a
    stream; advancing over the unseen tokens keeps each step O(delta).
    """

    def __init__(
        self,
        tokenizer: TokenizerLike,
        special: SpecialTokenIds,
        *,
        stop_at_tool: bool,
        handover: ToolHandover | None = None,
    ):
        self._tokenizer = tokenizer
        self._special = special
        self._stop_at_tool = stop_at_tool
        self._handover = handover
        self._reset()

    def _reset(self) -> None:
        handover = self._handover
        self._ids: list[int] = []
        self._open: _OpenMessage | None = None
        # A stop token ended the output run.
        self._finished: bool = False
        self._reasoning_parts: list[str] = []
        self._content_parts: list[str] = []
        self._reasoning_seen: bool = False
        self._content_seen: bool = False
        if handover is not None:
            if handover.reasoning:
                self._reasoning_parts.append(handover.reasoning)
            if handover.content:
                self._content_parts.append(handover.content)
            self._reasoning_seen = handover.reasoning_seen
            self._content_seen = handover.content_seen
        self.calls: list[StreamedToolCall] = []
        # Stream position of the first valid tool call's <|output|>.
        self.tool_start: int | None = None

    @property
    def consumed(self) -> int:
        """Number of stream tokens consumed so far."""
        return len(self._ids)

    def advance(self, previous_len: int, current_ids: Sequence[int]) -> tuple[str, str]:
        """Consume the tokens beyond ``previous_len`` and return the new
        (reasoning, content) text."""
        if previous_len != len(self._ids):
            # The caller broke the cumulative-stream contract (a fresh
            # request reusing this instance, or interleaved n>1 choices);
            # rebuilding once is cheaper than misclassifying.
            self._reset()
        for token_id in current_ids[len(self._ids) :]:
            self._ids.append(token_id)
            self._push(token_id)
        reasoning = "".join(self._reasoning_parts)
        content = "".join(self._content_parts)
        self._reasoning_parts.clear()
        self._content_parts.clear()
        return reasoning, content

    def handover(self, reasoning: str, content: str) -> ToolHandover:
        """The ids from the first valid tool call on, carrying the text
        that the step which reached it produced."""
        assert self.tool_start is not None
        return ToolHandover(
            self._ids[self.tool_start :],
            reasoning=reasoning,
            content=content,
            reasoning_seen=self._reasoning_seen,
            content_seen=self._content_seen,
        )

    @property
    def _stopped(self) -> bool:
        return self._finished or (self._stop_at_tool and self.tool_start is not None)

    def _push(self, token_id: int) -> None:
        if self._stopped:
            return
        special = self._special
        if token_id == special.output:
            self._close(ended=False)
            self._open = _OpenMessage(start=len(self._ids) - 1)
        elif token_id == special.end:
            # Between messages this is a stray end token and a no-op.
            self._close(ended=True)
        elif token_id == special.input:
            # The model does not write input messages; one cuts off the
            # open message and its text is dropped.
            self._close(ended=False)
        elif token_id in special.stops:
            self._close(ended=False)
            self._finished = True
        elif self._open is not None:
            self._push_text(self._open, token_id)
        # Text outside output messages is dropped.

    def _push_text(self, message: _OpenMessage, token_id: int) -> None:
        message.ids.append(token_id)
        delta = self._pending_text(message)
        if delta and not delta.endswith("�"):
            message.prefix_offset = message.read_offset
            message.read_offset = len(message.ids)
            message.prefix_text = self._tokenizer.decode(
                message.ids[message.prefix_offset :]
            )
            self._on_text(message, delta)

    def _pending_text(self, message: _OpenMessage) -> str:
        new_text = self._tokenizer.decode(message.ids[message.prefix_offset :])
        return new_text[len(message.prefix_text) :]

    def _close(self, ended: bool) -> None:
        message = self._open
        if message is None:
            return
        self._open = None
        # A message that ends mid-character emits the partial character
        # now; nothing will complete it anymore.
        tail = self._pending_text(message)
        if tail:
            self._on_text(message, tail)
        if message.kind is MessageKind.TOOL_CALL and not self._stopped:
            self._end_tool_call(message, ended)

    def _on_text(self, message: _OpenMessage, delta: str) -> None:
        if message.kind is None:
            message.kind_line += delta
            kind, newline, delta = message.kind_line.partition("\n")
            if not newline:
                return
            self._begin(message, kind.strip())
        if not delta:
            return
        if message.kind is MessageKind.TOOL_CALL:
            self._push_tool_call(message, delta)
        else:
            assert message.kind is not None
            self._emit(message, message.kind, delta)

    def _begin(self, message: _OpenMessage, kind: str) -> None:
        if not is_known_kind(kind):
            logger.warning("Unsupported output message kind %r; kept as content.", kind)
        message.kind = classify_kind(kind)

    def _emit(self, message: _OpenMessage, kind: MessageKind, text: str) -> None:
        if not text:
            return
        if kind is MessageKind.REASONING:
            if self._reasoning_seen and not message.emitted:
                text = "\n" + text
            self._reasoning_parts.append(text)
            self._reasoning_seen = True
        else:
            if self._content_seen and not message.emitted:
                text = "\n" + text
            self._content_parts.append(text)
            self._content_seen = True
        message.emitted = True

    def _push_tool_call(self, message: _OpenMessage, delta: str) -> None:
        if message.call_index is not None:
            self.calls[message.call_index].arguments += delta
            return
        message.held += delta
        if message.invalid:
            return
        parts = message.held.split("\n", 2)
        if len(parts) < 3:
            return
        header = parse_tool_call_header(parts[0], parts[1])
        if header is None:
            # Held until the message ends; see _end_tool_call.
            message.invalid = True
            return
        message.call_index = len(self.calls)
        self.calls.append(
            StreamedToolCall(id=header.id, name=header.name, arguments=parts[2])
        )
        message.held = ""
        if self.tool_start is None:
            self.tool_start = message.start

    def _end_tool_call(self, message: _OpenMessage, ended: bool) -> None:
        if message.call_index is not None:
            call = self.calls[message.call_index]
            if not call.arguments:
                # The serving layer flushes unstreamed arguments only onto
                # an existing tool-call delta, so a call without arguments
                # must stream its "{}" itself.
                call.arguments = "{}"
            return
        if ended:
            logger.warning(
                "Tool call without an id or a name; returned as content: %r",
                message.held,
            )
            self._emit(message, MessageKind.CONTENT, message.held)
        else:
            logger.warning(
                "Cut-off tool call without an id or a name; dropped: %r",
                message.held,
            )
