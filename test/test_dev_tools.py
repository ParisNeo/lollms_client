
"""LCP dev_tools toolset: console watch, log tail, screenshots, multi-language tests."""
from __future__ import annotations

import importlib.util
import sys
import time
import tempfile
from pathlib import Path

TOOLS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src" / "lollms_client" / "tools_bindings" / "lcp" / "default_tools" / "dev_tools" / "TOOLS.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("dev_tools_TOOLS", TOOLS_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Env:
    def __init__(self, wd: Path):
        self.tool_context = {"working_dir": str(wd)}


def test_tool_surface_complete():
    m = _load()
    for name in (
        "tool_dev_console_start", "tool_dev_console_read", "tool_dev_console_write",
        "tool_dev_console_search", "tool_dev_console_stop", "tool_dev_console_list",
        "tool_dev_tail_log", "tool_dev_search_log", "tool_dev_screenshot",
        "tool_dev_run_tests", "tool_dev_lint",
    ):
        assert hasattr(m, name), f"missing {name}"


def test_console_lifecycle(tmp_path):
    m = _load()
    env = _Env(tmp_path)
    started = m.tool_dev_console_start("echo alpha && echo beta", env=env)
    assert started["success"], started
    sid = started["session_id"]
    time.sleep(1.0)
    read = m.tool_dev_console_read(sid, env=env)
    assert read["success"]
    assert "alpha" in read["output"]
    listed = m.tool_dev_console_list(env=env)
    assert listed["success"] and any(s["session_id"] == sid for s in listed["sessions"])
    assert m.tool_dev_console_stop(sid, env=env)["success"]


def test_tail_log_and_search(tmp_path):
    m = _load()
    env = _Env(tmp_path)
    log = tmp_path / "app.log"
    log.write_text("boot\nERROR: db down\nretry\nERROR: timeout\n", encoding="utf-8")
    tail = m.tool_dev_tail_log(str(log), lines=2, env=env)
    assert tail["success"] and "ERROR: timeout" in tail["output"]
    hits = m.tool_dev_search_log(str(log), "ERROR", env=env)
    assert hits["success"] and hits["hits"] == 2


def test_run_tests_python_autodetect(tmp_path):
    m = _load()
    env = _Env(tmp_path)
    (tmp_path / "test_one.py").write_text("def test_ok():\n    assert 2 + 2 == 4\n", encoding="utf-8")
    res = m.tool_dev_run_tests(str(tmp_path), env=env)
    assert res["language"] == "python"
    assert res["summary"].get("passed", 0) >= 1
    assert res["success"] is True


def test_screenshot_returns_png(tmp_path):
    m = _load()
    env = _Env(tmp_path)
    res = m.tool_dev_screenshot(env=env)
    # A headless CI runner may not have a screenshot backend; then we expect a clean error.
    if res.get("success"):
        assert Path(res["image_filename"]).is_file()
        assert res["image_filename"].endswith(".png")
        assert res["image_b64"]
    else:
        assert res.get("error")
