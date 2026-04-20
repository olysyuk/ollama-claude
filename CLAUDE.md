# CRITICAL: TOOL CALLING FORMAT

This proxy transforms XML tool call tags to add the `antml:` namespace prefix that Claude Code expects.

## THE TRANSFORMATION

The prefix is: `antml:` (referred to as `{ANTML_PREFIX}` in examples below)

The proxy converts standard XML tags to antml-prefixed tags:

| Input (from Ollama model) | Output (to Claude Code) |
|---------------------------|-------------------------|
| `<function_calls>` | `<{ANTML_PREFIX}function_calls>` |
| `<invoke name="X">` | `<{ANTML_PREFIX}invoke name="X">` |
| `<parameter name="X">` | `<{ANTML_PREFIX}parameter name="X">` |
| `</parameter>` | `</{ANTML_PREFIX}parameter>` |
| `</invoke>` | `</{ANTML_PREFIX}invoke>` |
| `</function_calls>` | `</{ANTML_PREFIX}function_calls>` |

**Input from Ollama (without prefix):**
```xml
<function_calls>
  <invoke name="Read">
    <parameter name="file_path">/path/to/file</parameter>
  </invoke>
</function_calls>
```

**Output to Claude Code (with {ANTML_PREFIX} prefix):**
```xml
<{ANTML_PREFIX}function_calls>
  <{ANTML_PREFIX}invoke name="Read">
    <{ANTML_PREFIX}parameter name="file_path">/path/to/file</{ANTML_PREFIX}parameter>
  </{ANTML_PREFIX}invoke>
</{ANTML_PREFIX}function_calls>
```

## PROJECT SUMMARY

This is a streaming proxy that transforms XML tool call tags from Ollama models to add the `antml:` prefix that Claude Code expects.

### Key Files

- `ollama_claude_proxy/proxy.py` - Main proxy implementation with SSE streaming transformation
- `bin/ollama-claude` - Wrapper script to start proxy and Claude Code
- `tests/` - Unit and functional tests

### How It Works

1. Models output XML without the antml: prefix
2. Proxy buffers characters from `<` until `>` to handle chunked responses
3. Complete tags are transformed to add the prefix
4. Transformed stream is sent to Claude Code

This solves the problem that Ollama models output OpenAPI/Harmony-style tool calls while Claude Code expects antml:-prefixed XML.
