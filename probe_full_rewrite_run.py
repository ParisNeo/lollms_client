"""Reproduce the full-rewrite artefact update bug in _sync_tool_artifacts."""
import sys, tempfile, shutil, os, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_discussion._db import LollmsDataManager


class MockClient:
    def __init__(self):
        self.debug = False
        self.llm = self
        self.model_name = "test-model"
        self.binding_name = "test-binding"
        self.ai_name = "Assistant"
    def count_tokens(self, t): return len(t.split())
    def count_image_tokens(self, i): return 256
    def remove_thinking_blocks(self, t): return t
    def generate_text(self, p, **k): return "ok"


def main():
    tmp = tempfile.mkdtemp(prefix="probe_fr_")
    try:
        db = LollmsDataManager("sqlite:///:memory:")
        disc = LollmsDiscussion.create_new(
            lollms_client=MockClient(), db_manager=db,
            id="probe_full_rewrite", workspace_path=tmp, autosave=True,
        )
        ws = Path(disc.workspace_data_path)
        ws.mkdir(parents=True, exist_ok=True)

        # 1) Simulate a tool creating a file + initial artefact sync.
        target = ws / "hello.py"
        target.write_text("print('v1')\n", encoding="utf-8")
        # Snapshot BEFORE (empty) vs AFTER (file present) => NEW file path
        files_before = {}
        files_after = {Path("hello.py"): {"path": target, "mtime": target.stat().st_mtime_ns, "hash": (1,1), "content": None}}
        disc._sync_tool_artifacts("tool_write", files_before, files_after, None)
        art = disc.artefacts.get("hello.py")
        print("[CREATE] artefact:", None if art is None else art.get("content"))
        print("[CREATE] disk    :", target.read_text(encoding="utf-8").strip())

        # 2) FULL REWRITE: same file path, new content.
        time.sleep(0.02)
        target.write_text("print('v2-rewritten')\n", encoding="utf-8")
        files_before = {Path("hello.py"): {"path": target, "mtime": 1, "hash": (1,1), "content": None}}
        files_after = {Path("hello.py"): {"path": target, "mtime": target.stat().st_mtime_ns, "hash": (2,2), "content": None}}
        disc._sync_tool_artifacts("tool_write", files_before, files_after, None)
        art = disc.artefacts.get("hello.py")
        updated = None if art is None else art.get("content")
        print("[REWRITE] artefact:", updated)
        print("[REWRITE] disk    :", target.read_text(encoding="utf-8").strip())
        print("[REWRITE] MATCH   :", (updated or "").strip() == target.read_text(encoding="utf-8").strip())
        disc.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()