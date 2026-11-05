"""Fake LLM-jp tokenizers implementing the subset of the tokenizer API
used by the parsers (get_vocab / encode / decode)."""

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from vllm.entrypoints.generate.base.protocol import DeltaMessage
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )

# Harmony special tokens as single tokens, with the ids of the real
# LLM-jp-4 tokenizer where known; the rest are arbitrary but must not
# collide with the dynamically assigned ids (>= 1000).
_SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<|return|>": 2,
    "<|constrain|>": 8,
    "<|channel|>": 9,
    "<|start|>": 10,
    "<|end|>": 11,
    "<|message|>": 12,
    "<|call|>": 13,
}

# Words that the real LLM-jp-4 tokenizer encodes as single tokens.
_WORD_TOKEN_IDS: dict[str, int] = {
    "assistant": 12811,
    "final": 2520,
}

# Byte-fallback simulation: the three ids are the bytes of "あ". Like
# real byte-fallback, decode handles a run of byte tokens atomically —
# a malformed run decodes to one U+FFFD per byte.
MULTIBYTE_CHAR_IDS: tuple[int, int, int] = (900, 901, 902)

_MULTIBYTE_ID_SET = frozenset(MULTIBYTE_CHAR_IDS)


class FakeLlmjp4Tokenizer:
    """Seeded tokens are matched greedily; everything else is tokenized
    per character, so encode/decode round-trip exactly."""

    def __init__(self) -> None:
        self._token_to_id: dict[str, int] = {
            **_SPECIAL_TOKEN_IDS,
            **_WORD_TOKEN_IDS,
        }
        self._id_to_token: dict[int, str] = {
            token_id: token for token, token_id in self._token_to_id.items()
        }
        self._seeded_tokens: list[str] = sorted(
            self._token_to_id, key=len, reverse=True
        )
        self._next_id: int = 1000

    def get_vocab(self) -> dict[str, int]:
        return dict(self._token_to_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        token_ids: list[int] = []
        position = 0
        while position < len(text):
            for token in self._seeded_tokens:
                if text.startswith(token, position):
                    token_ids.append(self._token_to_id[token])
                    position += len(token)
                    break
            else:
                token_ids.append(self._char_id(text[position]))
                position += 1
        return token_ids

    def decode(self, token_ids: list[int], **kwargs: object) -> str:
        parts: list[str] = []
        position = 0
        while position < len(token_ids):
            if token_ids[position] in _MULTIBYTE_ID_SET:
                # Real byte-fallback decodes a run of consecutive byte
                # tokens as one unit: adding one byte can invalidate the
                # whole run (decode([E3,81,82,E3]) is 4x U+FFFD, not
                # "あ" + U+FFFD).
                run_end = position
                while (
                    run_end < len(token_ids) and token_ids[run_end] in _MULTIBYTE_ID_SET
                ):
                    run_end += 1
                run = token_ids[position:run_end]
                chars = len(run) // len(MULTIBYTE_CHAR_IDS)
                if run == list(MULTIBYTE_CHAR_IDS) * chars:
                    parts.append("あ" * chars)
                else:
                    parts.append("�" * len(run))
                position = run_end
                continue
            parts.append(self._id_to_token[token_ids[position]])
            position += 1
        return "".join(parts)

    def _char_id(self, char: str) -> int:
        if char not in self._token_to_id:
            self._token_to_id[char] = self._next_id
            self._id_to_token[self._next_id] = char
            self._next_id += 1
        return self._token_to_id[char]


@pytest.fixture
def fake_tokenizer() -> FakeLlmjp4Tokenizer:
    return FakeLlmjp4Tokenizer()


# llm-jp-chat-v5e special tokens with the ids of the real tokenizer; id
# 11 is a reserved special token that never appears in the syntax.
_V5E_SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<|startoftext|>": 1,
    "<|endoftext|>": 2,
    "<|input|>": 8,
    "<|output|>": 9,
    "<|end|>": 10,
    "<|reserved_344|>": 11,
    "<|return|>": 12,
}

# Kind words that the real tokenizer encodes as single tokens, carrying
# the "▁" that its normalizer prepends to text after a special token.
_V5E_WORD_TOKEN_IDS: dict[str, int] = {
    "▁think": 924,
    "▁answer": 1538,
    "▁tool": 5306,
}


class FakeLlmJpChatV5eTokenizer:
    """Mirrors the whitespace handling of the llm-jp-chat-v5e tokenizer:
    the normalizer prepends "▁" to each text segment (the text between
    special tokens) and turns spaces into "▁"; decode turns "▁" back into
    spaces and drops one space at the very start of the decoded string.
    So decode([<|output|>, ▁think, \\n]) is "<|output|> think\\n" while
    decode([▁think, \\n]) is "think\\n".

    Seeded words are matched greedily; everything else is tokenized per
    character. MULTIBYTE_CHAR_IDS decode like in FakeLlmjp4Tokenizer.
    """

    def __init__(self) -> None:
        self._token_to_id: dict[str, int] = {
            **_V5E_SPECIAL_TOKEN_IDS,
            **_V5E_WORD_TOKEN_IDS,
        }
        self._id_to_token: dict[int, str] = {
            token_id: token for token, token_id in self._token_to_id.items()
        }
        self._special_tokens: list[str] = sorted(
            _V5E_SPECIAL_TOKEN_IDS, key=len, reverse=True
        )
        self._words: list[str] = sorted(_V5E_WORD_TOKEN_IDS, key=len, reverse=True)
        self._next_id: int = 1000

    def get_vocab(self) -> dict[str, int]:
        return dict(self._token_to_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode like the full tokenizer: special-token strings become
        special tokens."""
        token_ids: list[int] = []
        segment_start = position = 0
        while position < len(text):
            special = next(
                (t for t in self._special_tokens if text.startswith(t, position)),
                None,
            )
            if special is None:
                position += 1
                continue
            if segment_start < position:
                token_ids += self.encode_text(text[segment_start:position])
            token_ids.append(self._token_to_id[special])
            position += len(special)
            segment_start = position
        if segment_start < len(text):
            token_ids += self.encode_text(text[segment_start:])
        return token_ids

    def encode_text(self, text: str) -> list[int]:
        """Encode one text segment; special-token strings stay text, as
        when llm-jp-chat-v5e renders a message body."""
        normalized = "▁" + text.replace(" ", "▁")
        token_ids: list[int] = []
        position = 0
        while position < len(normalized):
            for word in self._words:
                if normalized.startswith(word, position):
                    token_ids.append(self._token_to_id[word])
                    position += len(word)
                    break
            else:
                token_ids.append(self._char_id(normalized[position]))
                position += 1
        return token_ids

    def decode(self, token_ids: list[int], **kwargs: object) -> str:
        parts: list[str] = []
        position = 0
        while position < len(token_ids):
            if token_ids[position] in _MULTIBYTE_ID_SET:
                run_end = position
                while (
                    run_end < len(token_ids) and token_ids[run_end] in _MULTIBYTE_ID_SET
                ):
                    run_end += 1
                run = token_ids[position:run_end]
                chars = len(run) // len(MULTIBYTE_CHAR_IDS)
                if run == list(MULTIBYTE_CHAR_IDS) * chars:
                    parts.append("あ" * chars)
                else:
                    parts.append("�" * len(run))
                position = run_end
                continue
            parts.append(self._id_to_token[token_ids[position]])
            position += 1
        text = "".join(parts).replace("▁", " ")
        return text[1:] if text.startswith(" ") else text

    def _char_id(self, char: str) -> int:
        if char not in self._token_to_id:
            self._token_to_id[char] = self._next_id
            self._id_to_token[self._next_id] = char
            self._next_id += 1
        return self._token_to_id[char]


@pytest.fixture
def fake_v5e_tokenizer() -> FakeLlmJpChatV5eTokenizer:
    return FakeLlmJpChatV5eTokenizer()


# A multi-turn llm-jp-chat-v5e prompt as the chat template renders it.
V5E_PROMPT = (
    "<|startoftext|><|input|>user\nHi<|end|><|input|>effort\nlow<|end|><|return|>"
    + "<|output|>think\nOld reasoning<|end|>"
    + "<|output|>answer\nOld answer<|end|><|return|>"
    + "<|input|>user\nAnd now?<|end|><|input|>effort\nhigh<|end|><|return|>"
)


def run_vllm_parser(
    tokenizer: FakeLlmJpChatV5eTokenizer,
    request: "ChatCompletionRequest",
    token_ids: list[int],
    chunk_size: int,
    tool_parser_name: str | None = None,
) -> tuple[tuple[str | None, str | None, list], list["DeltaMessage"]]:
    """Run vLLM's own Parser composition the way the serving layer does,
    non-streaming (parse) and streaming (parse_delta)."""
    from vllm.parser import ParserManager

    parser_cls = ParserManager.get_parser(
        tool_parser_name=tool_parser_name,
        reasoning_parser_name="llm_jp_chat_v5e",
        enable_auto_tools=tool_parser_name is not None,
    )
    prompt_ids = tokenizer.encode(V5E_PROMPT)
    # vLLM's output text leaves out the stop token.
    text_ids = token_ids[:-1] if token_ids[-1] == 12 else token_ids

    non_streaming = parser_cls(tokenizer, request.tools).parse(
        tokenizer.decode(text_ids),
        request,
        enable_auto_tools=tool_parser_name is not None,
        model_output_token_ids=token_ids,
    )

    parser = parser_cls(tokenizer, request.tools)
    deltas = []
    for start in range(0, len(token_ids), chunk_size):
        end = min(start + chunk_size, len(token_ids))
        previous_text = tokenizer.decode(text_ids[:start])
        delta = parser.parse_delta(
            delta_text=tokenizer.decode(text_ids[:end])[len(previous_text) :],
            delta_token_ids=token_ids[start:end],
            request=request,
            prompt_token_ids=prompt_ids,
            finished=end == len(token_ids),
        )
        if delta is not None:
            deltas.append(delta)
    return non_streaming, deltas
