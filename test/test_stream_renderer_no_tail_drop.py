
"""The CLI stream renderer must NOT silently drop the last characters of a
round. `ReportStreamFilter` holds a short lookahead tail while it checks
whether a `<tool`/`<report` tag is starting; the renderer must flush that
tail at end-of-round instead of leaving it in the buffer forever."""
from __future__ import annotations

import io

CLI = "src/lollms_client/apps/lollms_code/cli.py"


def _src() -> str:
    return io.open(CLI, encoding="utf-8").read()


def test_renderer_flushes_the_tool_block_filter():
    src = _src()
    assert "def _flush_tool_block_filter(self)" in src
    # flush() must release the filter's tail before markdown/finding flushes
    i = src.index("def flush(self):")
    block = src[i:i + 1400]
    assert "_flush_tool_block_filter()" in block
    assert block.index("_flush_tool_block_filter()") < block.index("_flush_markdown()")


def test_round_start_flushes_the_tool_block_filter():
    src = _src()
    i = src.index("MSG_TYPE_ROUND_START")
    block = src[i:i + 1600]
    assert "_flush_tool_block_filter()" in block


def test_filter_tail_is_ordinary_prose_after_flush():
    """A short chunk ending in plain text is only released by flush()."""
    from lollms_client.lollms_agentic.harness import ReportStreamFilter

    f = ReportStreamFilter()
    out = f.feed("Let me create the icon module fi")
    tail = f.flush()
    assert (out + tail) == "Let me create the icon module fi"
    # The un-flushed call really did hold something back
    assert len(tail) > 0
