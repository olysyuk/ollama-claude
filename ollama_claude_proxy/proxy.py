#!/usr/bin/env python3
"""
Ollama-Claude Proxy Server with True SSE Streaming

Transforms SSE streaming responses from Ollama to add the antml: prefix
to XML tool call tags that Claude Code expects.

Uses httpx for async streaming - transforms chunks in real-time.

Usage:
    python3 ollama-claude-proxy.py

Then point ANTHROPIC_BASE_URL to http://localhost:11435

Dependencies:
    pip install httpx uvicorn starlette
"""

import asyncio
import json
import sys
from typing import AsyncIterator, Tuple

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse, Response
from starlette.routing import Route
import uvicorn

# Configuration
OLLAMA_URL = "http://localhost:11434"
PROXY_PORT = 11435
DEBUG = True  # Set to True for verbose logging
NUM_CTX = 24576  # Context size for Ollama (Claude Code sends ~24k tokens)

# XML tag transformations: add antml: prefix using simple string replacement
# This avoids regex complexity and is more reliable for streaming chunks
ANTML_PREFIX = "antml:"
TAG_TRANSFORMS = [
    # (pattern_without_prefix, replacement_with_prefix)
    ("<function_calls>", f"<{ANTML_PREFIX}function_calls>"),
    ("</function_calls>", f"</{ANTML_PREFIX}function_calls>"),
    ("<invoke name=", f"<{ANTML_PREFIX}invoke name="),
    ("</invoke>", f"</{ANTML_PREFIX}invoke>"),
    ("<parameter name=", f"<{ANTML_PREFIX}parameter name="),
    ("</parameter>", f"</{ANTML_PREFIX}parameter>"),
]


def debug_log(msg: str):
    """Log debug messages to stderr."""
    if DEBUG:
        sys.stderr.write(f"[proxy] {msg}\n")
        sys.stderr.flush()


def transform_text(text: str) -> str:
    """Apply all XML tag transformations to text."""
    result = text
    for old, new in TAG_TRANSFORMS:
        # Only transform if not already prefixed
        if old in result and new not in result:
            result = result.replace(old, new)
    return result


def transform_sse_data(data: dict) -> dict:
    """Transform text content within SSE JSON data."""
    if data.get('type') == 'content_block_delta':
        delta = data.get('delta', {})
        if delta.get('type') == 'text_delta' and 'text' in delta:
            original = delta['text']
            transformed = transform_text(original)
            if original != transformed:
                debug_log(f"Transformed: {repr(original)} -> {repr(transformed)}")
                delta['text'] = transformed
    return data


async def stream_and_transform(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: dict,
    body: bytes | None,
) -> AsyncIterator[bytes]:
    """
    Stream response from upstream, transforming SSE events in real-time.

    This generator owns the lifecycle of the httpx response stream.
    """
    response = await client.send(
        client.build_request(method, url, headers=headers, content=body),
        stream=True,
    )

    try:
        content_type = response.headers.get('content-type', '')
        is_sse = 'text/event-stream' in content_type

        debug_log(f"Response: {response.status_code}, Content-Type: {content_type}, SSE: {is_sse}")

        buffer = ""

        async for chunk in response.aiter_bytes():
            text = chunk.decode('utf-8', errors='replace')

            if not is_sse:
                # Non-SSE response: just transform and yield
                yield transform_text(text).encode('utf-8')
                continue

            # SSE response: buffer and process complete events
            buffer += text

            # Process complete SSE events (separated by double newline)
            while '\n\n' in buffer:
                event_end = buffer.index('\n\n') + 2
                event = buffer[:event_end]
                buffer = buffer[event_end:]

                # Process lines in this event
                transformed_lines = []
                for line in event.split('\n'):
                    if line.startswith('data: '):
                        json_str = line[6:]
                        if json_str and json_str != '[DONE]':
                            try:
                                data = json.loads(json_str)
                                data = transform_sse_data(data)
                                transformed_lines.append('data: ' + json.dumps(data, ensure_ascii=False))
                                continue
                            except json.JSONDecodeError:
                                debug_log(f"Failed to parse JSON: {json_str[:100]}")
                    transformed_lines.append(line)

                transformed_event = '\n'.join(transformed_lines)
                if not transformed_event.endswith('\n\n'):
                    transformed_event += '\n\n'

                yield transformed_event.encode('utf-8')

        # Yield any remaining buffer content
        if buffer:
            yield transform_text(buffer).encode('utf-8')
    finally:
        await response.aclose()


async def proxy_request(request: Request) -> Response:
    """Forward request to Ollama and stream transformed response."""
    target_url = f"{OLLAMA_URL}{request.url.path}"
    if request.url.query:
        target_url += f"?{request.url.query}"

    debug_log(f"{request.method} {target_url}")

    # Prepare headers (filter out hop-by-hop headers)
    headers = {}
    skip_headers = {'host', 'connection', 'transfer-encoding', 'keep-alive'}
    for key, value in request.headers.items():
        if key.lower() not in skip_headers:
            headers[key] = value

    # Read request body and inject num_ctx for Ollama
    body = await request.body()
    if body and '/v1/messages' in request.url.path:
        try:
            body_json = json.loads(body)
            # Inject options with num_ctx for Ollama
            if 'options' not in body_json:
                body_json['options'] = {}
            body_json['options']['num_ctx'] = NUM_CTX
            body = json.dumps(body_json).encode('utf-8')
            headers['content-length'] = str(len(body))
            debug_log(f"Injected num_ctx={NUM_CTX}")
        except json.JSONDecodeError:
            pass

    # Create async client - it will be kept alive by the generator
    client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))

    try:
        # Make initial request to get response headers
        response = await client.send(
            client.build_request(
                request.method,
                target_url,
                headers=headers,
                content=body if body else None,
            ),
            stream=True,
        )

        content_type = response.headers.get('content-type', '')
        is_sse = 'text/event-stream' in content_type

        debug_log(f"Response: {response.status_code}, Content-Type: {content_type}, SSE: {is_sse}")

        # Prepare response headers
        response_headers = {}
        skip_response_headers = {'transfer-encoding', 'connection', 'content-length'}
        for key, value in response.headers.items():
            if key.lower() not in skip_response_headers:
                response_headers[key] = value

        async def generate():
            """Generator that streams and transforms, then cleans up.

            Key insight: XML tags like <function_calls> can be split across
            multiple SSE text_delta events. We buffer text starting from '<'
            until we see '>', then transform the complete tag.
            """
            try:
                buffer = ""
                # Buffer for incomplete XML tags (starts with <, waiting for >)
                tag_buffer = ""

                async for chunk in response.aiter_bytes():
                    text = chunk.decode('utf-8', errors='replace')

                    if not is_sse:
                        yield transform_text(text).encode('utf-8')
                        continue

                    buffer += text

                    while '\n\n' in buffer:
                        event_end = buffer.index('\n\n') + 2
                        event = buffer[:event_end]
                        buffer = buffer[event_end:]

                        transformed_lines = []
                        for line in event.split('\n'):
                            if line.startswith('data: '):
                                json_str = line[6:]
                                if json_str and json_str != '[DONE]':
                                    try:
                                        data = json.loads(json_str)

                                        # Handle text_delta specially - buffer tags
                                        if (data.get('type') == 'content_block_delta' and
                                            data.get('delta', {}).get('type') == 'text_delta'):

                                            chunk_text = data['delta'].get('text', '')
                                            output_text = ""

                                            for char in chunk_text:
                                                if tag_buffer:
                                                    # We're inside a potential tag
                                                    tag_buffer += char
                                                    if char == '>':
                                                        # Tag complete - transform and output
                                                        transformed_tag = transform_text(tag_buffer)
                                                        output_text += transformed_tag
                                                        if tag_buffer != transformed_tag:
                                                            debug_log(f"Transformed: {repr(tag_buffer)} -> {repr(transformed_tag)}")
                                                        tag_buffer = ""
                                                elif char == '<':
                                                    # Start buffering a tag
                                                    tag_buffer = char
                                                else:
                                                    # Regular character
                                                    output_text += char

                                            data['delta']['text'] = output_text

                                        transformed_lines.append('data: ' + json.dumps(data, ensure_ascii=False))
                                        continue
                                    except json.JSONDecodeError:
                                        pass
                            transformed_lines.append(line)

                        transformed_event = '\n'.join(transformed_lines)
                        if not transformed_event.endswith('\n\n'):
                            transformed_event += '\n\n'

                        yield transformed_event.encode('utf-8')

                # Flush any remaining tag buffer
                if tag_buffer:
                    debug_log(f"Flushing incomplete tag buffer: {repr(tag_buffer)}")
                if buffer:
                    yield transform_text(buffer + tag_buffer).encode('utf-8')
            finally:
                await response.aclose()
                await client.aclose()

        return StreamingResponse(
            generate(),
            status_code=response.status_code,
            headers=response_headers,
            media_type=content_type,
        )

    except httpx.ConnectError as e:
        await client.aclose()
        debug_log(f"Connection error: {e}")
        return Response(
            content=json.dumps({'error': f'Failed to connect to Ollama: {e}'}),
            status_code=502,
            media_type='application/json',
        )
    except httpx.TimeoutException as e:
        await client.aclose()
        debug_log(f"Timeout: {e}")
        return Response(
            content=json.dumps({'error': f'Request timeout: {e}'}),
            status_code=504,
            media_type='application/json',
        )
    except Exception as e:
        await client.aclose()
        debug_log(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return Response(
            content=json.dumps({'error': str(e)}),
            status_code=500,
            media_type='application/json',
        )


async def handle_options(request: Request) -> Response:
    """Handle CORS preflight requests."""
    return Response(
        status_code=200,
        headers={
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
            'Access-Control-Allow-Headers': '*',
        },
    )


# Create Starlette app with catch-all routes
app = Starlette(
    debug=DEBUG,
    routes=[
        Route('/{path:path}', proxy_request, methods=['GET', 'POST', 'PUT', 'DELETE']),
        Route('/{path:path}', handle_options, methods=['OPTIONS']),
        Route('/', proxy_request, methods=['GET', 'POST', 'PUT', 'DELETE']),
        Route('/', handle_options, methods=['OPTIONS']),
    ],
)


def main():
    print(f"Ollama-Claude streaming proxy on http://127.0.0.1:{PROXY_PORT}")
    print(f"Forwarding to {OLLAMA_URL}")
    print(f"Debug mode: {DEBUG}")
    sys.stdout.flush()

    uvicorn.run(
        app,
        host='127.0.0.1',
        port=PROXY_PORT,
        log_level='warning' if not DEBUG else 'info',
    )


if __name__ == '__main__':
    main()
