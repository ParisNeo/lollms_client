
import sys, tempfile, shutil, time, os
from pathlib import Path
sys.path.insert(0, 'src')
from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_discussion._db import LollmsDataManager


class M:
    def __init__(self):
        self.debug = False
        self.llm = self
        self.model_name = 'm'
        self.binding_name = 'b'
        self.ai_name = 'A'

    def count_tokens(self, t):
        return len(t.split())

    def count_image_tokens(self, i):
        return 256

    def remove_thinking_blocks(self, t):
        return t

    def generate_text(self, p, **k):
        return 'ok'


tmp = tempfile.mkdtemp(prefix='dbg_fr_')
try:
    dbp = os.path.join(tmp, 'd.db').replace('\\', '/')
    db = LollmsDataManager('sqlite:///' + dbp)
    disc = LollmsDiscussion.create_new(lollms_client=M(), db_manager=db, id='dbg', workspace_path=tmp, autosave=True)
    ws = Path(disc.workspace_data_path)
    ws.mkdir(parents=True, exist_ok=True)
    t = ws / 'h.py'
    t.write_text("print('v1')\n")

    disc._sync_tool_artifacts('w', {}, {Path('h.py'): {'path': t, 'mtime': t.stat().st_mtime_ns, 'hash': (1, 1), 'content': None}}, None)

    time.sleep(0.02)
    t.write_text("print('v2')\n")
    fa = {'path': t, 'mtime': t.stat().st_mtime_ns, 'hash': (2, 2), 'content': None}
    fb = {'path': t, 'mtime': 1, 'hash': (1, 1), 'content': None}

    orig = disc.artefacts.update
    def wrap(*a, **k):
        print('[UPDATE CALL] new_content=', repr(k.get('new_content')))
        return orig(*a, **k)
    disc.artefacts.update = wrap

    disc._sync_tool_artifacts('w', {Path('h.py'): fb}, {Path('h.py'): fa}, None)
    art = disc.artefacts.get('h.py')
    print('[FINAL] artefact content=', repr(art.get('content') if art else None))
    disc.close()
finally:
    shutil.rmtree(tmp, ignore_errors=True)
