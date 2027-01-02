
"""The worker's live stream must not leak raw <tool …>…</tool> XML or the
<report>…</report> block — both are surfaced elsewhere (tool panel / report
panel). Only ordinary prose reaches the user."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.harness import ReportStreamFilter


def _feed_all(f: ReportStreamFilter, chunks):
    return "".join(f.feed(c) for c in chunks) + f.flush()


def test_tool_block_is_hidden_from_the_stream():
    f = ReportStreamFilter()
    chunks = [
        "I will write the file now.\n",
        '<tool name="tool_write_file">\n<file_name>src/theme.rs</file_name>\n',
        "<content>huge content…</content>\n</tool>\n",
        "Done with the file.",
    ]
    out = _feed_all(f, chunks)
    # Prose is preserved verbatim; the block (and its trailing newline) is gone.
    assert out.startswith("I will write the file now.")
    assert out.endswith("Done with the file.")
    assert "<tool" not in out
    assert "tool_write_file" not in out
    assert "src/theme.rs" not in out


def test_report_block_is_hidden_from_the_stream():
    f = ReportStreamFilter()
    out = _feed_all(f, ["Working…", "<report>all good</report>", " bye"])
    assert out == "Working… bye"
    assert "<report" not in out


def test_chunk_split_inside_the_tag_still_suppresses():
    f = ReportStreamFilter()
    # split mid-tag: "<to" + "ol" + " …"
    out = _feed_all(f, ["Hello ", "<to", 'ol name="x">body</to', "ol>", " world"])
    assert out == "Hello  world"


def test_plain_prose_passes_through_untouched():
    f = ReportStreamFilter()
    text = "Just some ordinary text with < and > symbols."
    assert _feed_all(f, [text]) == text


def test_main_agent_payload_is_swallowed_even_when_chunked():
    """The exact leaked shape from a main-agent run: a <tool name="...">
    block carrying a document body, split across arbitrary stream chunks."""
    payload = (
        'The build is green.\n'
        '<tool name="tool_save_finding">\n'
        '<content>acrobat_clone builds clean</content>\n'
        '</tool>\n'
        'Next step done.'
    )
    f = ReportStreamFilter()
    chunks = [payload[i:i + 13] for i in range(0, len(payload), 13)]
    out = _feed_all(f, chunks)
    assert "<tool" not in out
    assert "acrobat_clone" not in out
    assert "The build is green." in out
    assert "Next step done." in out


def test_cli_and_gui_use_the_filter_as_safety_net():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    cli = (root / "src/lollms_client/apps/lollms_code/cli.py").read_text(encoding="utf-8")
    gui = (root / "src/lollms_client/apps/lollms_code/gui/agent_bridge.py").read_text(encoding="utf-8")
    assert "def _filter_tool_blocks" in cli
    assert "_filter_tool_blocks(clean_chunk)" in cli
    assert "_tool_block_filter" in gui
