# Ollama-Claude Proxy

A streaming proxy that enables [Claude Code](https://github.com/anthropics/claude-code) to work with local [Ollama](https://ollama.com) models.

## The Problem

Claude Code expects tool calls to use XML tags with the `antml:` namespace prefix (e.g., `<function_calls>`). However, models running on Ollama output standard XML tags without this prefix.

This proxy intercepts streaming responses and transforms the XML tags in real-time, adding the required `antml:` prefix so Claude Code can parse the tool calls correctly.

## Status: Working

Tested with `gpt-oss:20b` and other models that support tool calling.

### What It Does

1. **Listens** on port 11435
2. **Forwards** requests to Ollama on port 11434
3. **Transforms** streaming SSE responses in real-time, adding `antml:` prefix to tool call XML tags:
   - `<function_calls>` → `<function_calls>`
   - `<invoke name=...>` → `<invoke name=...>`
   - `<parameter name=...>` → `<parameter name=...>`
   - All closing tags similarly transformed

### Key Challenge Solved: Chunked XML Tags

Models output XML in small chunks that can split tag names across chunks:
```
Chunk 1: "<function"
Chunk 2: "_calls>"
```

The proxy buffers characters from `<` until `>`, then transforms the complete tag.

## Installation

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- [Ollama](https://ollama.com) running locally
- [Claude Code](https://github.com/anthropics/claude-code) CLI installed

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/ollama-claude.git
cd ollama-claude

# Install dependencies with uv
uv sync

# Or with pip
pip install -e .
```

### Create a Custom Ollama Model with Sufficient Context

Claude Code sends ~24k tokens in requests. Most Ollama models default to 8k context, which causes truncation. Create a custom model with larger context:

```bash
# Create a 24k context model (sufficient for Claude Code)
ollama create gpt-oss-24k -f - <<EOF
FROM gpt-oss:20b
PARAMETER num_ctx 24576
EOF

# Verify it was created
ollama list | grep gpt-oss-24k
```

#### Available Context Sizes

| Model Name | Context Size | Use Case |
|------------|--------------|----------|
| `gpt-oss:20b` | 8k (default) | Too small for Claude Code |
| `gpt-oss-24k` | 24k | Basic Claude Code usage |
| `gpt-oss-32k` | 32k | Standard development |
| `gpt-oss-64k` | 64k | Larger codebases |

## Usage

### Quick Start

```bash
# Start Ollama (if not already running)
ollama serve

# Start the proxy
uv run python -m ollama_claude_proxy

# In another terminal, use Claude Code with the proxy
export ANTHROPIC_AUTH_TOKEN=ollama
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL="http://localhost:11435"
claude --model gpt-oss-24k
```

### Using the Wrapper Script

Copy the `bin/ollama-claude` wrapper script to your PATH:

```bash
cp bin/ollama-claude ~/.local/bin/
chmod +x ~/.local/bin/ollama-claude

# Now just run:
ollama-claude
```

The wrapper script automatically:
- Sets the required environment variables
- Starts the proxy if not running
- Launches Claude Code with the correct model

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `PROXY_PORT` | `11435` | Port for the proxy server |
| `NUM_CTX` | `24576` | Context size to inject into requests |

### Proxy Configuration

Edit `ollama_claude_proxy/proxy.py` to modify:

```python
OLLAMA_URL = "http://localhost:11434"  # Ollama server
PROXY_PORT = 11435                      # Proxy listens here
DEBUG = True                            # Enable debug logging
NUM_CTX = 24576                         # Context size
```

## Other Compatible Models

Models that should work (sufficient context + tool capability):

- `qwen3-coder` (262k context, 30.5B params)
- `qwen2.5-coder:32b` (32k context)
- `deepseek-coder-v2` (128k context)
- Any model that can follow Claude's tool calling XML format

## Running Tests

```bash
# Unit tests (no external dependencies)
uv run --with pytest pytest tests/test_transform.py -v

# Functional tests (requires Ollama + proxy running)
uv run --with pytest pytest tests/test_functional.py -v
```

## Debugging

### Check proxy logs
```bash
tail -f /tmp/ollama-claude-proxy.log
```

### Check Ollama logs
```bash
tail -f ~/.ollama/logs/server.log
```

### Key log patterns

**Successful transformation:**
```
[proxy] Transformed: '<function_calls>' -> '<function_calls>'
```

**Context working correctly (in Ollama logs):**
```
KvSize:24576  # Shows configured context size
```

**Context overflow (increase num_ctx if you see this):**
```
"truncating input prompt" limit=8192 prompt=23644
```

## Project Structure

```
ollama-claude/
├── README.md                   # This file
├── CLAUDE.md                   # Instructions for Claude Code
├── pyproject.toml              # Python project configuration
├── bin/
│   └── ollama-claude           # Wrapper script
├── ollama_claude_proxy/
│   ├── __init__.py
│   ├── __main__.py             # python -m support
│   └── proxy.py                # Main proxy implementation
└── tests/
    ├── test_transform.py       # Unit tests
    └── test_functional.py      # Integration tests
```

## License

MIT
