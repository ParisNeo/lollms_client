
"""
Functional verification for LollmsDiscussion context compression.

Runs against a real in-memory LollmsDiscussion (no network, no LLM calls:
chunk summarization is stubbed by a deterministic fake summarizer).

Prints exactly ONE compact line:  RESULT=<pass>/<total> rc=<0|1>
Exits 0 iff every check passed (proper CI contract).
"""

import sys

# Keep a single, machine-checkable result line and be quiet otherwise.
_RESULTS = []


def check(name, condition):
    _RESULTS.append((name, bool(condition)))


def _run():
    from lollms_client.lollms_discussion import LollmsDiscussion
    from lollms_client.lollms_discussion._mixin_compression import (
        CompressionMixin,
        DEFAULT_COMPRESSION_THRESHOLD,
    )

    # ── 1. Mixin wiring ────────────────────────────────────────────────
    check("mixin-in-mro", CompressionMixin in LollmsDiscussion.__mro__)
    check("default-threshold", DEFAULT_COMPRESSION_THRESHOLD == 0.95)

    for meth in (
        "compress_context",
        "should_compress_context",
        "invalidate_compression",
        "get_compression_marker",
        "is_compression_valid",
    ):
        check(f"has-{meth}", hasattr(LollmsDiscussion, meth))

    # ── 2. Build an in-memory discussion with a real history chain ─────
    class _FakeClient:
        """Minimal stand-in; compression never calls the LLM client.

        `count_tokens` is required by `get_context_status` (used to compute the
        usage ratio that gates compression), so provide a deterministic
        word-based estimator instead of a real tokenizer.
        """

        def count_tokens(self, text, *args, **kwargs):
            if not text:
                return 0
            return max(1, len(str(text)) // 4)

    disc = LollmsDiscussion.create_new(
        lollms_client=_FakeClient(),
        auto_create_db=False,
    )

    # Seed a linear branch of user/assistant messages with sizeable content.
    for i in range(12):
        disc.add_message(
            sender="user" if i % 2 == 0 else "assistant",
            sender_type="user" if i % 2 == 0 else "assistant",
            content=("turn %d " % i) + ("x" * 500),
            parent_id=disc.active_branch_id,
        )
    tip = disc.active_branch_id

    # ── 3. Threshold gating: a huge threshold must SKIP ────────────────
    skipped = disc.compress_context(threshold=99.0, force=False)
    check("skips-under-threshold", skipped.get("status") == "skipped")

    # ── 4. Force a compression pass with a stubbed summarizer ──────────
    calls = {"n": 0}

    def fake_summarizer(text, index, total):
        calls["n"] += 1
        return "SUMMARY(%d chars)" % len(text)

    applied = disc.compress_context(
        force=True,
        strategy="auto",
        summarize_fn=fake_summarizer,
        max_chunk_chars=2000,
    )
    check("applied-status", applied.get("status") == "applied")
    check("summarizer-called", calls["n"] >= 1)

    # ── 5. Marker persisted + valid on the same branch ─────────────────
    marker = disc.get_compression_marker()
    check("marker-persisted", marker is not None)
    check("compression-valid-after", disc.is_compression_valid())

    # ── 6. Branching away (fork) invalidates the marker ────────────────
    # Fork from the very first message → an ancestor chain that does NOT
    # include the compressed protected prefix, so the marker must drop.
    first_id = None
    for m in disc.get_branch(tip):
        first_id = m.id
        break
    if first_id is not None:
        disc.fork_from(first_id, initial_content="new branch")
        # switch back to the original tip first, then to the fork's leaf
        fork_leaf = disc.active_branch_id
        disc.switch_branch(fork_leaf)
        disc._invalidate_compression_if_stale(reason="verify")
        check("marker-invalidated-on-fork", disc.get_compression_marker() is None)
    else:
        check("marker-invalidated-on-fork", False)

    # ── 7. Callback telemetry emitted ──────────────────────────────────
    events = []

    def cb(text, msg_type, meta):
        events.append((msg_type.name, meta))

    disc.compress_context(force=True, summarize_fn=fake_summarizer, callback=cb)
    names = [e[0] for e in events]
    check("emits-start", any("COMPRESSION_START" in n for n in names))
    check("emits-done", any("COMPRESSION_DONE" in n for n in names))


def main():
    try:
        _run()
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write("EXC %s: %s\n" % (type(exc).__name__, exc))
        print("RESULT=0/1 rc=1")
        return 1

    passed = sum(1 for _, ok in _RESULTS if ok)
    total = len(_RESULTS)
    ok = passed == total and total > 0
    print("RESULT=%d/%d rc=%d" % (passed, total, 0 if ok else 1))
    if not ok:
        for name, good in _RESULTS:
            if not good:
                sys.stderr.write("FAILED: %s\n" % name)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
