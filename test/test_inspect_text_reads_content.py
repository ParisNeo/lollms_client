
"""
Regression tests for the inspect_text LCP toolset content-reading fix.

Historical failure: `tool_read_chars`, `tool_read_lines`, and `tool_grep_file`
returned generic metadata (size / mtime / a preview placeholder) for EVERY file
instead of reading the actual text. The tools must read any code or text-based
file and only fall back to metadata (with a recommendation to forward to the
matching office tool) for genuine binaries such as .docx / .xlsx / .pptx / .pdf.

The orchestrator chdirs into the active workspace before invoking any LCP tool,
so CWD is authoritative — the tests below rely on that.
"""
from pathlib import Path

import pytest

from lollms_client.tools_bindings.lcp.default_tools.inspect_text import TOOLS


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A workspace with text/code files and a fake office binary."""
    root = tmp_path / "work"
    root.mkdir()

    (root / "code.py").write_text(
        "import os\n\n\ndef main():\n    print('hello world')\n",
        encoding="utf-8",
    )
    (root / "notes.txt").write_text("alpha\nbeta\nneedle-line\ngamma\n", encoding="utf-8")
    (root / "README.md").write_text("# Title\n\nSome markdown body.\n", encoding="utf-8")

    # Fake a binary office file: a real zip container is NOT required — the
    # detector keys on extension first, so any bytes under .docx suffice.
    (root / "report.docx").write_bytes(b"PK\x03\x04 fake docx payload \x00\x01\x02")
    (root / "sheet.xlsx").write_bytes(b"PK\x03\x04 fake xlsx payload \x00\x01\x02")

    monkeypatch.chdir(root)
    return root


# ---------------------------------------------------------------------------
# Text / code files must return REAL content, not metadata.
# ---------------------------------------------------------------------------

def test_read_chars_returns_real_code(workspace):
    result = TOOLS.tool_read_chars("code.py", 0, 200)
    assert result["success"] is True, result
    output = result["output"]
    assert "import os" in output
    assert "print('hello world')" in output
    # It must not degenerate into a metadata-only response.
    assert "is_binary" not in output


def test_read_lines_returns_real_code(workspace):
    result = TOOLS.tool_read_lines("code.py", 1, 100)
    assert result["success"] is True, result
    output = result["output"]
    assert "def main():" in output
    assert "hello world" in output


def test_grep_file_searches_real_content(workspace):
    result = TOOLS.tool_grep_file("notes.txt", "needle", context_lines=1)
    assert result["success"] is True, result
    assert "needle-line" in result["output"]


def test_read_chars_reads_markdown_body(workspace):
    result = TOOLS.tool_read_chars("README.md", 0, 500)
    assert result["success"] is True, result
    assert "Some markdown body." in result["output"]


# ---------------------------------------------------------------------------
# Binary files must return structured metadata + a forwarding recommendation.
# ---------------------------------------------------------------------------

def _assert_honest_binary_metadata(result):
    """Binary reads must return metadata describing a CANDIDATE reader, never
    promise forwarding (the target toolset may not be mounted in this session)."""
    assert result["success"] is False, result
    assert result.get("is_binary") is True
    # A candidate reader is named so callers can look it up among active tools...
    assert result["recommended_toolset"]
    assert result["required_flag"]
    # ...but the message must be conditional, not a guarantee of forwarding.
    message = result["error"].lower()
    assert "if" in message
    assert "active tools" in message
    # The inspect_text tool must never pretend to have read the binary as text.
    assert "output" not in result


def test_read_chars_binary_returns_metadata_with_forwarding(workspace):
    result = TOOLS.tool_read_chars(file_name="report.docx")
    _assert_honest_binary_metadata(result)
    assert "word" in result["recommended_tool"].lower()
    assert result["recommended_toolset"] == "word_tools"


def test_read_lines_binary_returns_metadata_with_forwarding(workspace):
    (workspace / "data.xlsx").write_bytes(b"PK\x03\x04 fake xlsx payload")
    result = TOOLS.tool_read_lines(file_name="data.xlsx")
    _assert_honest_binary_metadata(result)
    assert "excel" in result["recommended_tool"].lower() or "sheet" in result["recommended_tool"].lower()
    assert result["recommended_toolset"] == "excel_tools"


def test_grep_file_binary_returns_metadata_with_forwarding(workspace):
    (workspace / "slides.pptx").write_bytes(b"PK\x03\x04 fake pptx payload")
    result = TOOLS.tool_grep_file(file_name="slides.pptx", pattern="x")
    _assert_honest_binary_metadata(result)
    assert "powerpoint" in result["recommended_tool"].lower()
    assert result["recommended_toolset"] == "powerpoint_tools"


# ---------------------------------------------------------------------------
# Edge cases.
# ---------------------------------------------------------------------------

def test_read_chars_empty_text_file(workspace):
    (workspace / "empty.txt").write_text("", encoding="utf-8")
    result = TOOLS.tool_read_chars("empty.txt", 0, 10)
    assert result["success"] is True, result
    assert "empty" in result["output"].lower()


def test_read_lines_clamps_start_below_one(workspace):
    result = TOOLS.tool_read_lines("notes.txt", 0, 2)
    assert result["success"] is True, result
    assert "alpha" in result["output"]


def test_grep_file_no_match(workspace):
    result = TOOLS.tool_grep_file("notes.txt", "definitely-not-there")
    assert result["success"] is True, result
    assert "no matches" in result["output"].lower()


def test_missing_file_reports_error(workspace):
    result = TOOLS.tool_read_chars("missing.txt", 0, 10)
    assert result["success"] is False
    assert "error" in result
