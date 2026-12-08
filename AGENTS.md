# Development guidelines

## General principles

- Use English for all repository content, including documentation, code comments, commit messages, issues, and pull requests.
- Before changing behavior, read the affected implementation and its tests to understand the existing inputs and outputs.
- Keep changes focused on the requested task. Update `README.md` when a change affects how users configure or run the plugin.

## Parser implementation

- Keep shared Harmony message parsing and classification in `llm_jp_vllm/llmjp4/harmony.py`. Use the same classification rules in the reasoning and tool parsers.
- Streaming and non-streaming responses must agree on reasoning text, response content, and tool calls regardless of how tokens are split across chunks. For tool calls, preserve call order, function names, and argument values.
- When changing a vLLM integration, check compatibility with the minimum vLLM version declared in `pyproject.toml`.

## Verification

- When fixing a bug, check whether an existing test reproduces it. Add a regression test if the case is missing.
- Use the fake tokenizer in `tests/conftest.py` for parser unit tests.
- After changing Python code, run `./checks.sh` for Ruff and mypy, then run `uv run pytest` for the test suite.
