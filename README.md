# vLLM plugins for LLM-jp models

This repository contains vLLM plugins which are necessary to launch LLM-jp models
with vLLM entrypoints.

## Installation

```shell
uv pip install llm-jp-vllm
```

The above command installs `llm-jp-vllm` directory onto your environment's `site-packages`.

## Usage

This repository works with the plugin mechanism on vLLM.

```shell
vllm serve {llm-jp-4 model} \
  --trust-remote-code \
  --reasoning-parser llmjp4 \
  --reasoning-parser-plugin llm_jp_vllm.llmjp4
```

### Tool calling

The `llmjp4` tool parser converts Harmony-format tool calls (including
the parallel call extension of LLM-jp-4) into OpenAI-compatible
`tool_calls`, for both streaming and non-streaming responses:

```shell
vllm serve {llm-jp-4 model} \
  --trust-remote-code \
  --reasoning-parser llmjp4 \
  --reasoning-parser-plugin llm_jp_vllm.llmjp4 \
  --enable-auto-tool-choice \
  --tool-call-parser llmjp4 \
  --tool-parser-plugin llm_jp_vllm.llmjp4
```

## llm-jp-chat-v5e

Models that use the llm-jp-chat-v5e chat format are served with the
`llm_jp_chat_v5e` parsers. The reasoning parser returns `think` messages
as `reasoning` and `answer` messages as `content`:

```shell
vllm serve {llm-jp-chat-v5e model} \
  --reasoning-parser llm_jp_chat_v5e \
  --reasoning-parser-plugin llm_jp_vllm.llm_jp_chat_v5e
```

The tool parser converts `tool` messages, including several calls in one
response, into OpenAI-compatible `tool_calls` with the call ids written by
the model, for both streaming and non-streaming responses:

```shell
vllm serve {llm-jp-chat-v5e model} \
  --reasoning-parser llm_jp_chat_v5e \
  --reasoning-parser-plugin llm_jp_vllm.llm_jp_chat_v5e \
  --enable-auto-tool-choice \
  --tool-call-parser llm_jp_chat_v5e \
  --tool-parser-plugin llm_jp_vllm.llm_jp_chat_v5e
```

- The chat template of the format requires `reasoning_effort` (`none`,
  `minimal`, `low`, `medium`, `high`, `xhigh` or `max`) in every request.
- A tool call without an id is invalid output. No id is invented for it:
  its body is returned as `content`, or dropped if the message was cut off.
- Streaming responses are parsed on token ids. Non-streaming responses are
  parsed from the detokenized text, so a message body that contains a
  special token string such as `<|end|>` as plain text is split there.

## Development

```shell
uv sync --all-extras --dev
./checks.sh  # ruff / mypy
uv run pytest
```
