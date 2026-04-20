#!/usr/bin/env python3
"""
Unit tests for ollama-claude-proxy transformation functions.
Run with: uv run pytest
"""

import json
import pytest

from ollama_claude_proxy import (
    transform_text,
    transform_sse_data,
    TAG_TRANSFORMS,
    ANTML_PREFIX,
)


class TestTransformText:
    """Tests for the transform_text function."""

    def test_transform_function_calls_opening(self):
        """Test transformation of opening function_calls tag."""
        input_text = "<" + "function_calls>"
        expected = "<" + ANTML_PREFIX + "function_calls>"
        result = transform_text(input_text)
        assert result == expected

    def test_transform_function_calls_closing(self):
        """Test transformation of closing function_calls tag."""
        input_text = "</" + "function_calls>"
        expected = "</" + ANTML_PREFIX + "function_calls>"
        result = transform_text(input_text)
        assert result == expected

    def test_transform_invoke_opening(self):
        """Test transformation of opening invoke tag."""
        input_text = "<" + "invoke name=" + '"Read">'
        expected = "<" + ANTML_PREFIX + "invoke name=" + '"Read">'
        result = transform_text(input_text)
        assert result == expected

    def test_transform_invoke_closing(self):
        """Test transformation of closing invoke tag."""
        input_text = "</" + "invoke>"
        expected = "</" + ANTML_PREFIX + "invoke>"
        result = transform_text(input_text)
        assert result == expected

    def test_transform_parameter_opening(self):
        """Test transformation of opening parameter tag."""
        input_text = "<" + "parameter name=" + '"file_path">'
        expected = "<" + ANTML_PREFIX + "parameter name=" + '"file_path">'
        result = transform_text(input_text)
        assert result == expected

    def test_transform_parameter_closing(self):
        """Test transformation of closing parameter tag."""
        input_text = "</" + "parameter>"
        expected = "</" + ANTML_PREFIX + "parameter>"
        result = transform_text(input_text)
        assert result == expected

    def test_transform_full_tool_call(self):
        """Test transformation of a complete tool call block."""
        # Build input without antml: prefix
        input_lines = [
            "<" + "function_calls>",
            "<" + 'invoke name="Read">',
            "<" + 'parameter name="file_path">/path/to/file</' + "parameter>",
            "</" + "invoke>",
            "</" + "function_calls>",
        ]
        input_text = "\n".join(input_lines)

        # Build expected with antml: prefix
        expected_lines = [
            "<" + ANTML_PREFIX + "function_calls>",
            "<" + ANTML_PREFIX + 'invoke name="Read">',
            "<" + ANTML_PREFIX + 'parameter name="file_path">/path/to/file</' + ANTML_PREFIX + "parameter>",
            "</" + ANTML_PREFIX + "invoke>",
            "</" + ANTML_PREFIX + "function_calls>",
        ]
        expected = "\n".join(expected_lines)

        result = transform_text(input_text)
        assert result == expected

    def test_no_transform_already_prefixed(self):
        """Test that already-prefixed tags are not double-transformed."""
        # Input already has antml: prefix
        input_text = "<" + ANTML_PREFIX + "function_calls>"
        expected = input_text  # Should remain unchanged
        result = transform_text(input_text)
        assert result == expected

    def test_no_transform_plain_text(self):
        """Test that plain text without tags is unchanged."""
        input_text = "Hello, this is just plain text with no XML tags."
        result = transform_text(input_text)
        assert result == input_text

    def test_mixed_content(self):
        """Test text with both tool calls and regular content."""
        input_text = "Let me read that file.\n<" + "function_calls>\n<" + 'invoke name="Read">'
        expected = "Let me read that file.\n<" + ANTML_PREFIX + "function_calls>\n<" + ANTML_PREFIX + 'invoke name="Read">'
        result = transform_text(input_text)
        assert result == expected


class TestTransformSSEData:
    """Tests for the transform_sse_data function."""

    def test_transform_text_delta(self):
        """Test transformation of SSE text_delta event."""
        input_data = {
            "type": "content_block_delta",
            "delta": {
                "type": "text_delta",
                "text": "<" + "function_calls>"
            }
        }
        expected_text = "<" + ANTML_PREFIX + "function_calls>"

        result = transform_sse_data(input_data)
        assert result["delta"]["text"] == expected_text

    def test_no_transform_other_event_types(self):
        """Test that non-text_delta events are unchanged."""
        input_data = {
            "type": "message_start",
            "message": {"id": "123"}
        }
        result = transform_sse_data(input_data)
        assert result == input_data

    def test_no_transform_non_text_delta(self):
        """Test that content_block_delta with non-text type is unchanged."""
        input_data = {
            "type": "content_block_delta",
            "delta": {
                "type": "tool_use",
                "data": "something"
            }
        }
        result = transform_sse_data(input_data)
        assert result == input_data


class TestTagTransforms:
    """Tests for TAG_TRANSFORMS configuration."""

    def test_all_transforms_defined(self):
        """Verify all required transforms are defined."""
        # Check we have transforms for all expected tags
        transform_dict = dict(TAG_TRANSFORMS)

        assert "<" + "function_calls>" in transform_dict
        assert "</" + "function_calls>" in transform_dict
        assert "<" + "invoke name=" in transform_dict
        assert "</" + "invoke>" in transform_dict
        assert "<" + "parameter name=" in transform_dict
        assert "</" + "parameter>" in transform_dict

    def test_transforms_add_prefix(self):
        """Verify all transforms add the antml: prefix."""
        for old, new in TAG_TRANSFORMS:
            assert ANTML_PREFIX in new, f"Transform for '{old}' should add '{ANTML_PREFIX}'"
            assert ANTML_PREFIX not in old, f"Original '{old}' should not have '{ANTML_PREFIX}'"
