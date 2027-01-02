
"""The missing-required-parameter guard must keep the CONSOLE notice compact
(a raw model-facing instruction with an XML example used to flood the terminal)
while the MODEL still receives the full corrective text in the tool result."""
from __future__ import annotations

import io

SRC = "src/lollms_client/tools_bindings/lcp/__init__.py"


def _src() -> str:
    return io.open(SRC, encoding="utf-8").read()


def test_console_notice_is_compact_and_model_gets_full_text():
    src = _src()
    # The console warning is built from a small dedicated string…
    assert "_console = (" in src
    assert "parameter(s) {', '.join(_missing_required)}" in src
    # …and the full model-facing message is still returned in the result.
    assert '"error": _msg' in src
    # No raw dump of the whole instruction into the console any more.
    assert 'ASCIIColors.warning(f"[LCP execute_tool] ⚠️ {_msg}")' not in src


def test_full_message_still_carries_the_xml_example():
    src = _src()
    assert "Emit EACH parameter as its OWN child tag, e.g. " in src
    assert "never wrap the whole payload in one <parameter> tag" in src
