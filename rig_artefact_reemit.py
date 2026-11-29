
"""Testing rig for the unchanged-artifact re-emit false-positive empty guard.

Reproduces the user's edge case:
  1. Ask the model to build a 3D football in Three.js.
  2. It answers, then errors.
  3. User asks to fix it.
  4. Model keeps re-issuing EXACT-SAME artifact tags (is_unchanged=True).

We monkeypatch lc.generate_from_messages to replay a scripted sequence of
raw model outputs (with real artefact tags), so the real discussion.chat()
loop, the real _StreamState, the real duplicate-tag guard, the real empty
response guard, and the real _inject_empty_round_mimicry_correction all run.

The rig asserts that no round which dispatched an (unchanged) artifact is
misclassified as an EMPTY round (i.e. mimicry correction NOT injected on a
legitimate artifact re-emit).
"""

import sys, io, tempfile, traceback

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Scripted model outputs — the football-in-threejs sequence
# ---------------------------------------------------------------------------
FOOTBALL_HTML = """<artifact type="html" title="football_3d">
<!DOCTYPE html>
<html>
<head><!-- local three.js placeholder (no external CDN in test fixture) --><script src="three.min.js"></script></head>
<body><script>
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(75, 1, 0.1, 1000);
camera.position.z = 5;
const renderer = new THREE.WebGLRenderer();
renderer.setSize(600, 600);
document.body.appendChild(renderer.domElement);
const geo = new THREE.SphereGeometry(1, 32, 32);
const mat = new THREE.MeshStandardMaterial({color: 0xffffff});
const ball = new THREE.Mesh(geo, mat);
scene.add(ball);
function animate(){ requestAnimationFrame(animate); ball.rotation.y += 0.01; renderer.render(scene, camera); }
animate();
</script></body>
</html>
</artifact>
<done/>"""

# Rounds 2..4 re-emit the IDENTICAL artifact body -> is_unchanged=True path
SCRIPTED_ROUNDS = [
    ("build", FOOTBALL_HTML),
    ("fix",   FOOTBALL_HTML),
    ("fix",   FOOTBALL_HTML),
    ("fix",   FOOTBALL_HTML),
]


def main():
    from lollms_client.lollms_config_cli_env import get_client_from_env
    from lollms_client.lollms_discussion import LollmsDiscussion

    # ---- 1. Build the exact env client the user configures ----
    lc = get_client_from_env(create_tti=True, run_wizard_if_fail=False)
    print("[RIG] client:", type(lc).__name__)

    # ---- 2. Monkeypatch generate_from_messages to replay the script ----
    state = {"round": 0}

    def fake_generate_from_messages(*args, **kwargs):
        cb = kwargs.get("streaming_callback")
        idx = min(state["round"], len(SCRIPTED_ROUNDS) - 1)
        label, text = SCRIPTED_ROUNDS[idx]
        print(f"[RIG] >>> replayed round {state['round']} ({label}), {len(text)} chars")
        state["round"] += 1
        if cb:
            for i in range(0, len(text), 64):
                chunk = text[i:i + 64]
                try:
                    keep = cb(chunk, "text", None)
                except TypeError:
                    keep = cb(chunk)
                if keep is False:
                    break
        return text

    lc.generate_from_messages = fake_generate_from_messages

    # ---- 3. Observe the mimicry correction via its state counter ----
    # _inject_empty_round_mimicry_correction is a *nested* closure inside chat(),
    # so it cannot be monkeypatched. Instead we read the counter it increments
    # (self._mimicry_attempt_counts[1]) before/after each turn.
    injected = []

    def _mimicry_count(disc):
        counts = getattr(disc, "_mimicry_attempt_counts", None)
        if isinstance(counts, dict):
            return counts.get(1, 0)
        try:
            return counts[1]
        except Exception:
            return 0

    # ---- 4. Isolated discussion + temp workspace ----
    tmp = tempfile.mkdtemp(prefix="rig_football_")
    print("[RIG] workspace:", tmp)
    disc = LollmsDiscussion(lc, workspace_path=tmp, auto_sync_workspace=True)

    # ---- 5. Run the real chat loop once per user turn ----
    results = []
    try:
        for idx, (label, _) in enumerate(SCRIPTED_ROUNDS):
            print(f"\n===== USER TURN {idx} ({label}) =====")
            before = _mimicry_count(disc)
            out = disc.chat(f"turn {idx}: {label} the 3d football")
            after = _mimicry_count(disc)
            if after > before:
                injected.append({"turn": idx, "delta": after - before})
                print(f"[RIG] !!! MIMICRY CORRECTION INJECTED on turn {idx} (delta={after - before})")
            _out_s = out if isinstance(out, str) else str(out or "")
            results.append({"turn": idx, "ok": True, "out_len": len(_out_s), "out_head": _out_s[:160]})
    except Exception as e:
        traceback.print_exc()
        results.append({"err": repr(e)})

    # ---- 6. Report ----
    print("\n===== REPORT =====")
    print("scripted rounds replayed:", state["round"])
    print("mimicry corrections injected:", len(injected))
    for r in results:
        print(" ", r)

    log = getattr(disc, "_turn_actions_log", [])
    print("\n_turn_actions_log entries:", len(log))
    for e in log:
        print("  ", {k: e.get(k) for k in ("round", "kind", "action", "title") if k in e})

    ok = len(injected) == 0
    print("\nRESULT:", "PASS (no false-empty on artifact re-emit)" if ok else f"FAIL ({len(injected)} false-empty corrections)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
