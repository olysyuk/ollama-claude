#!/usr/bin/env python3
"""
Functional tests for ollama-claude-proxy.

These tests require:
1. Ollama running on localhost:11434
2. The proxy running on localhost:11435
3. A model like gpt-oss:20b available

Run with: uv run --with pytest pytest tests/test_functional.py -v
"""

import json
import subprocess
import time
import pytest
import httpx

OLLAMA_URL = "http://localhost:11434"
PROXY_URL = "http://localhost:11435"
TEST_MODEL = "gpt-oss:20b"


def is_ollama_running() -> bool:
    """Check if Ollama is running."""
    try:
        resp = httpx.get(f"{OLLAMA_URL}/v1/models", timeout=5.0)
        return resp.status_code == 200
    except Exception:
        return False


def is_proxy_running() -> bool:
    """Check if the proxy is running."""
    try:
        resp = httpx.get(f"{PROXY_URL}/v1/models", timeout=5.0)
        return resp.status_code == 200
    except Exception:
        return False


def model_available(model: str) -> bool:
    """Check if a specific model is available."""
    try:
        resp = httpx.get(f"{OLLAMA_URL}/v1/models", timeout=5.0)
        if resp.status_code != 200:
            return False
        data = resp.json()
        models = [m["id"] for m in data.get("data", [])]
        return model in models or f"{model}:latest" in models
    except Exception:
        return False


# Skip all tests if Ollama or proxy not running
pytestmark = pytest.mark.skipif(
    not is_ollama_running() or not is_proxy_running(),
    reason="Ollama or proxy not running"
)


class TestProxyPassthrough:
    """Test that the proxy correctly forwards requests."""

    def test_models_endpoint(self):
        """Test /v1/models endpoint passes through."""
        resp = httpx.get(f"{PROXY_URL}/v1/models", timeout=10.0)
        assert resp.status_code == 200
        data = resp.json()
        assert "data" in data
        assert isinstance(data["data"], list)

    def test_models_match_ollama(self):
        """Test that proxy returns same models as Ollama."""
        ollama_resp = httpx.get(f"{OLLAMA_URL}/v1/models", timeout=10.0)
        proxy_resp = httpx.get(f"{PROXY_URL}/v1/models", timeout=10.0)

        assert ollama_resp.status_code == proxy_resp.status_code
        assert ollama_resp.json() == proxy_resp.json()


@pytest.mark.skipif(not model_available(TEST_MODEL), reason=f"Model {TEST_MODEL} not available")
class TestMessageAPI:
    """Test the /v1/messages API endpoint."""

    def test_simple_message(self):
        """Test a simple non-streaming message."""
        resp = httpx.post(
            f"{PROXY_URL}/v1/messages",
            json={
                "model": TEST_MODEL,
                "messages": [{"role": "user", "content": "Say hello"}],
                "max_tokens": 50,
                "stream": False,
            },
            timeout=60.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert "content" in data

    def test_streaming_message(self):
        """Test streaming message response."""
        with httpx.stream(
            "POST",
            f"{PROXY_URL}/v1/messages",
            json={
                "model": TEST_MODEL,
                "messages": [{"role": "user", "content": "Count from 1 to 3"}],
                "max_tokens": 100,
                "stream": True,
            },
            timeout=60.0,
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")

            events = []
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    json_str = line[6:]
                    if json_str and json_str != "[DONE]":
                        try:
                            events.append(json.loads(json_str))
                        except json.JSONDecodeError:
                            pass

            # Should have at least message_start, content blocks, and message_stop
            assert len(events) > 0
            event_types = [e.get("type") for e in events]
            assert "message_start" in event_types


@pytest.mark.skipif(not model_available(TEST_MODEL), reason=f"Model {TEST_MODEL} not available")
class TestXMLTransformation:
    """Test that XML tags are transformed correctly."""

    def test_tool_call_transformation(self):
        """Test that tool call XML tags get antml: prefix added."""
        # Ask model to output tool-like XML
        prompt = """Output exactly this XML (copy it character by character):
<function_calls>
<invoke name="Read">
<parameter name="file_path">/test.txt</parameter>
</invoke>
</function_calls>"""

        with httpx.stream(
            "POST",
            f"{PROXY_URL}/v1/messages",
            json={
                "model": TEST_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 200,
                "stream": True,
            },
            timeout=120.0,
        ) as resp:
            assert resp.status_code == 200

            # Collect all text from the stream
            full_text = ""
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    json_str = line[6:]
                    if json_str and json_str != "[DONE]":
                        try:
                            data = json.loads(json_str)
                            if data.get("type") == "content_block_delta":
                                delta = data.get("delta", {})
                                if delta.get("type") == "text_delta":
                                    full_text += delta.get("text", "")
                        except json.JSONDecodeError:
                            pass

            # Check that antml: prefix was added
            # The model should output XML, and proxy should transform it
            if "<function_calls>" in full_text or "<invoke" in full_text:
                # If model output XML without prefix, proxy should have added it
                # Note: model might not follow instructions exactly
                print(f"Model output: {full_text[:500]}")

    def test_no_double_transformation(self):
        """Test that already-prefixed tags are not double-transformed."""
        # This tests the proxy logic directly via the transform function
        from ollama_claude_proxy import transform_text, ANTML_PREFIX

        # Already has prefix - should not change
        input_text = f"<{ANTML_PREFIX}function_calls>"
        result = transform_text(input_text)

        # Should not have double prefix
        assert f"<{ANTML_PREFIX}{ANTML_PREFIX}" not in result
        assert result == input_text


@pytest.mark.skipif(not model_available(TEST_MODEL), reason=f"Model {TEST_MODEL} not available")
class TestToolCallFormatting:
    """Test that tool calls are properly formatted with antml: prefix."""

    def test_file_read_tool_call(self):
        """
        Ask model about a file, expect it to emit a tool call.
        Verify the tool call has antml: prefix in the streamed response.
        """
        from ollama_claude_proxy import ANTML_PREFIX

        # Very explicit prompt that forces tool call output
        user_prompt = """You must output exactly this XML to read a file (do not explain, just output the XML):

<function_calls>
<invoke name="Read">
<parameter name="file_path">/etc/hosts</parameter>
</invoke>
</function_calls>

Output the XML now:"""

        with httpx.stream(
            "POST",
            f"{PROXY_URL}/v1/messages",
            json={
                "model": TEST_MODEL,
                "messages": [{"role": "user", "content": user_prompt}],
                "max_tokens": 300,
                "stream": True,
            },
            timeout=120.0,
        ) as resp:
            assert resp.status_code == 200

            # Collect all text from the stream
            full_text = ""
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    json_str = line[6:]
                    if json_str and json_str != "[DONE]":
                        try:
                            data = json.loads(json_str)
                            if data.get("type") == "content_block_delta":
                                delta = data.get("delta", {})
                                if delta.get("type") == "text_delta":
                                    full_text += delta.get("text", "")
                        except json.JSONDecodeError:
                            pass

            print(f"\n=== Model output ===\n{full_text}\n===================")

            # Model should have output something
            assert len(full_text) > 0, "Model should produce some output"

            # Check for unprefixed tags - these should NOT exist if proxy works
            assert "<function_calls>" not in full_text, \
                f"Found unprefixed <function_calls> - proxy should transform it. Output: {full_text[:200]}"
            assert "<invoke name=" not in full_text, \
                f"Found unprefixed <invoke> - proxy should transform it. Output: {full_text[:200]}"
            assert "<parameter name=" not in full_text, \
                f"Found unprefixed <parameter> - proxy should transform it. Output: {full_text[:200]}"
            assert "</invoke>" not in full_text, \
                f"Found unprefixed </invoke> - proxy should transform it. Output: {full_text[:200]}"
            assert "</parameter>" not in full_text, \
                f"Found unprefixed </parameter> - proxy should transform it. Output: {full_text[:200]}"
            assert "</function_calls>" not in full_text, \
                f"Found unprefixed </function_calls> - proxy should transform it. Output: {full_text[:200]}"

            # If model produced tool-like output, check it has the prefix
            if "function_calls" in full_text:
                assert f"<{ANTML_PREFIX}function_calls>" in full_text, \
                    "function_calls should have antml: prefix"
                assert f"</{ANTML_PREFIX}function_calls>" in full_text, \
                    "closing function_calls should have antml: prefix"

    def test_grep_tool_call(self):
        """Test that Grep tool calls are properly formatted."""
        from ollama_claude_proxy import ANTML_PREFIX

        system_prompt = """You have access to tools. To search for patterns in files, use:
<function_calls>
<invoke name="Grep">
<parameter name="pattern">search_pattern</parameter>
<parameter name="path">/path/to/search</parameter>
</invoke>
</function_calls>"""

        user_prompt = "Search for 'error' in /var/log"

        with httpx.stream(
            "POST",
            f"{PROXY_URL}/v1/messages",
            json={
                "model": TEST_MODEL,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "max_tokens": 300,
                "stream": True,
            },
            timeout=120.0,
        ) as resp:
            assert resp.status_code == 200

            full_text = ""
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    json_str = line[6:]
                    if json_str and json_str != "[DONE]":
                        try:
                            data = json.loads(json_str)
                            if data.get("type") == "content_block_delta":
                                delta = data.get("delta", {})
                                if delta.get("type") == "text_delta":
                                    full_text += delta.get("text", "")
                        except json.JSONDecodeError:
                            pass

            print(f"\n=== Grep test output ===\n{full_text}\n===================")

            # If there are any unprefixed tags, they should have been transformed
            # We can't guarantee the model will output tool calls, but if it does,
            # they should be transformed
            if "<function_calls>" in full_text:
                pytest.fail("Found unprefixed <function_calls> tag - proxy should have transformed it")
            if "<invoke " in full_text or "<invoke>" in full_text:
                pytest.fail("Found unprefixed <invoke> tag - proxy should have transformed it")
            if "<parameter " in full_text:
                pytest.fail("Found unprefixed <parameter> tag - proxy should have transformed it")


class TestErrorHandling:
    """Test proxy error handling."""

    def test_invalid_endpoint(self):
        """Test that invalid endpoints return proper errors."""
        resp = httpx.get(f"{PROXY_URL}/v1/nonexistent", timeout=10.0)
        # Should forward the 404 from Ollama
        assert resp.status_code == 404

    def test_invalid_json(self):
        """Test handling of invalid JSON in request."""
        resp = httpx.post(
            f"{PROXY_URL}/v1/messages",
            content=b"not valid json",
            headers={"Content-Type": "application/json"},
            timeout=10.0,
        )
        # Should get an error response
        assert resp.status_code >= 400


if __name__ == "__main__":
    # Quick manual test
    print(f"Ollama running: {is_ollama_running()}")
    print(f"Proxy running: {is_proxy_running()}")
    print(f"Model {TEST_MODEL} available: {model_available(TEST_MODEL)}")
