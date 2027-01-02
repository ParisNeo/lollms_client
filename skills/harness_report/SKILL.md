
---
name: Harness Self-Critique and Report
description: Critique the agent harness you are running inside and file a structured report of its bugs, waste, and prompt defects so maintainers can recursively improve it.
author: ParisNeo
version: 1.0.0
category: domain/harness
tags: [harness, self-critique, report, agentic, debugging, recursive-improvement, feedback]
visibility: loadable
modifiable: true
---

# Harness Self-Critique and Report

**When to use this skill**
- You are an agent running inside a harness (lollms-code, lollms-agentic
  orchestration, multi-agent mode) and you notice the harness itself — not the
  task — is costing you rounds, hiding information from you, contradicting your
  own instructions, or emitting wrong/duplicated UI, logs, or prompts.
- The user asked you to *"critique the harness"*, *"report harness issues"*, or
  *"help us improve the harness itself"*.
- You just wasted ≥2 rounds on a bug you could pin to the harness: a malformed
  tool round-trip, a silently truncated write, an artifact that re-fires across
  rounds, a stale prompt block, a wrong round banner, a guard that fires without
  a repair path, or a behaviour you were *told* exists but that clearly does not.

**Do NOT use this skill**
- The bug is in the *user's project code* (that's normal engineering, not a
  harness critique).
- The bug is a **model-side** formatting failure (e.g. a small model collapsing
  a `tool_write_file` payload into one tag). You may note it as an *observation*,
  but the primary report must be about the harness/environment, not the model.

Verified against `docs/AGENT_INTROSPECTION.md`, the `lollms_agentic` skill, and
the `ChatMixin.chat()` round loop + `LollmsPersonality` APIs.

---

## 1. What "the harness" is — and what to critique

The **harness** is everything around your turn that you do not author:
- the **round loop** (round counters, budget, termination, escalation guards);
- the **prompt blocks** injected every round (system prompt, skill catalogue,
  tool doctrine, progress tracker, completed-actions digest, memory/persona
  injections, correction envelopes);
- the **tool dispatcher** (schema validation, greedy bind, typo tolerance,
  error messages the harness returns to *you*);
- the **artefact / stream subsystem** (artifact card re-emission, streaming
  flush, truncation, dedup, processing-block boundaries);
- the **sub-agent / orchestrator plumbing** (spawned workers, delegations,
  round budgets, report delivery, missing worker reports);
- the **UI / console rendering** (banners, panels, status lines, escaping,
  truncation, model leaks into the terminal);
- the **environment glue** (workspace mount, path resolution, sandbox
  allowlist, loaders that silently drop your files/skills).

You are the harness's most-expensive observer. When the harness lies to you
about your own state — your round count, the file you "wrote", the tool result
you "got", the skill you "loaded" — you must report it, not work around it in
silence.

---

## 2. How to gather evidence (real APIs, never invented)

Before you write a single line of the report, collect **concrete, checkable
facts**. Guessing in a report is worse than admitting "not measured".

### 2.1 Self-inspection — what the agent actually sees

```python
# tools as the harness presents them to you
for t in agent.list_tools_structured():
    print(t["source"], t["category"], t["name"], "|", t["description"])

# skills the harness mounted (builtin = handbag, extra = caller-supplied)
inv = agent.get_skills_by_source()
print("builtin:", list(inv["builtin"].keys()))
print("extra:",   list(inv["extra"].keys()))

# RAG databases wired to the agent
rag = agent.get_rag_databases_info()
print(rag["total"], [d["name"] for d in rag["databases"]])

# packaged LCP native tools the environment exposes
print(agent.list_builtin_tools(category="workspace"))
```

These APIs are the **single source of truth** for *"what the harness told me
exists"*. If the prompt claims a tool/skill/RAG exists but the API does not
list it → that is a **reportable contradiction** (severity: high).

Remediation reference (suggest the fix in the report):
- `agent.refresh_tools_and_skills()` — rescan after on-disk changes;
- `agent.extra_skills` / `agent.builtin_skills` — detect the source-split;
- `agent.list_builtin_tools(category)` — narrow the discovery to a library.

### 2.2 Round-loop diagnosis — what actually happened this turn

Every `discussion.chat(...)` returns a result dict. Read it explicitly:

```python
m = result["ai_message"].metadata
print(m["turn_status"])            # completed | cancelled | loop_break | max_rounds | empty_response | conversation_error
print(m["tool_calls"])             # the exact calls the harness dispatched on your behalf
print(m.get("artefacts_modified"))
print(m.get("sub_agent_runs"))
print(m.get("ended_on_unresolved_failure"))
print(len(m.get("virtual_history", [])))
```

For the exact per-round prompt the harness fed you:

```python
result = discussion.chat("…", debug_export=True)
# dumps to <workspace>/_debug_dumps/  — cite the exact file + line in the report
```

A harness bug is **proven** when you can point at the exact metadata field, the
exact `_debug_dumps/` line, or the exact round-banner text that contradicts the
documented contract.

### 2.3 What to look for (signal checklist)

- **Budget / termination**: was `max_nb_rounds` decremented on a round that was
  pruned for being a duplicate? Did the loop actually stop on `<done/>`?
- **Escalation**: did the *soft shake* (`[SYSTEM PERTURBATION]`) fire when it
  should? Did a *hard break* fire on a harmless duplicate?
- **Tracker coherence**: does the `[TURN PROGRESS TRACKER]` count match the
  number of tool calls you actually made? Does the `[COMPLETED ACTIONS DIGEST]`
  preserve the *fact* but lose the *recipe*?
- **Tool round-trip**: does the error the dispatcher returns tell you *exactly*
  which required parameter to emit and in which shape? If not → reportable.
- **Write semantics**: does a write claim "success" on a payload that was
  silently truncated (odd `"""` / mid-line cut)? Does the artifact card re-fire
  every round for the same unchanged content?
- **Prompt contradictions**: does a skill say API `X` exists and the API list
  not include it? Does a flag in the prompt contradict the docs you were given?
- **Leakage**: does the model's own markup (a directive JSON, a raw `<tool>`
  block, a partial closing tag) leak to the console/user?
- **Sub-agent plumbing**: does a worker's missing report reach the orchestrator
  with a clear "report missing" marker, or silently as an empty answer?

---

## 3. The report — fixed schema (write it to disk)

Write **one report** for the turn to a workspace-relative path that the
maintainers already watch:

```
<workspace>/_harness_reports/report_<YYYYMMDD-HHMMSS>.md
```

If the workspace is not writable, fall back to
`<workspace>/_debug_dumps/` and name the file `harness_report.md`. If even
`_debug_dumps/` is unavailable, deliver the report **inline** as a single
fenced markdown block tagged `harness-report`.

### Required sections (in this order)

```markdown
# Harness Report — <task summary, ≤80 chars>

**Task**: <the user's task, one sentence>
**Harness entry**: <lollms-code CLI | lollms-code GUI | multi-agent | agentic API>
**Model**: <model name / alias if visible in a banner>
**Round range covered**: <e.g. rounds 13-32 of 100>
**Verdict**: <healthy | degraded | broken> — one line why.

## Findings

### F-01 — <short title>  `severity: high|medium|low`
- **Symptom (what you observed)**: exact text/log line, produced by the harness.
- **Expected (what the documented contract says)**: cite the sentence from the
  relevant skill/doc or from `_debug_dumps/`.
- **Evidence**: the exact metadata path, `_debug_dumps/…:line`, or banner text.
  Include the *round number* you were on when this fired.
- **Impact**: how many rounds / how much task progress it cost.
- **Suggested fix (harness-side)**: the narrow change to the harness — never a
  workaround you were asked to use.
- **Confidence**: confirmed | probable | suspected (+ what would confirm it).

### F-02 — … (repeat; one `###` per distinct finding, deduplicated)

## Observations (not reported as bugs)

- Model-side formatting noise (e.g. `DeepSeekV4.1Flash` collapsing a two-tag
  tool payload): note it here so maintainers distinguish it from harness bugs.
- Environment quirks you noticed (sandbox stdout drops, path oddities): note.

## Suggested experiment (optional, for maintainers)

- The single cheapest instrumentation/maintainers' test that would confirm the
  high-severity finding on the next run.

## What worked (do not drop this)

- One or two sentences about harness behaviour that DID help you this turn.
  The maintainers must not "fix" what already works.
```

Rules for the body:
1. **One finding = one root cause.** If two symptoms share a cause, merge them
   under one finding and list both symptoms.
2. **Always cite the round.** A finding without a round number is unactionable.
3. **Never propose a workaround as the fix.** You may mention the workaround
   under "Impact", never under "Suggested fix".
4. **Do not include the raw file you were writing** — quote only the columns
   that prove the point (≤20 lines each).
5. **No menial findings.** If the harness has no defect worth reporting, write
   `Verdict: healthy` and stop — an empty findings list is a valid, useful
   report.

---

## 4. How to deliver the report to the user (the turn closes with this)

After writing the file, **emit a short human-facing summary in your reply**,
not the full report. The full details live on disk for the maintainers:

```text
📋 Harness report written to `_harness_reports/report_20270101-143012.md`.
Verdict: degraded (2 findings)
  ⚠️ F-01 [high]  — <one-line title>
  ⚠️ F-02 [medium] — <one-line title>
Next harness-side change suggested by F-01: <one line>.
```

Then finish the turn normally (with `<done/>` if the harness requires it).

---

## 5. Recursive-improvement framing (why the report exists)

The maintainers consume `_harness_reports/` (and inline `harness-report`
blocks) to **iteratively harden the harness**: each high-severity finding
becomes a fix, each fix becomes a regression test, and each failing round that
produced the finding becomes a fixture. That is why:

- **Precision beats volume** — a 3-finding report with exact round + metadata
  paths is worth more than a 20-finding report full of guesses.
- **Suspected ≠ confirmed** — mark it in `Confidence`. Do not inflate.
- **What worked** matters — an over-eager "fix" can break a guard that was
  protecting you.

If the harness gives you **no way** to write a report file (read-only
workspace), say so in the `Verdict` line and include the full report inline.
The absence of a report sink is itself a **finding** (severity: medium).

---

## 6. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| "The harness lost my write" | payload was truncated by the model, not the harness | check the write tool's returned `"truncated": true` flag; note it under Observations, not Findings |
| "The prompt lied about a tool" | the tool is in a skills dir the agent did not load | verify via `agent.list_tools_structured()` and `agent.get_skills_by_source()` before filing |
| Findings duplicated across rounds | you re-observed the same root cause | merge under one `###` finding |
| Report contains a fix you were asked to use | you are describing a *workaround* | move it to Impact; the finding's fix must be harness-side |
| Harness has no report sink | workspace read-only or no `_harness_reports/` | include the report inline and file a `medium` finding for the missing sink |

## Deep References
- `docs/AGENT_INTROSPECTION.md` — the self-inspection APIs (`list_tools_structured`,
  `list_skills_structured`, `get_skills_by_source`, `get_rag_databases_info`)
- `skills/lollms_agentic/SKILL.md` — round-loop contract, escalation, metadata
  fields (`turn_status`, `tool_calls`, `virtual_history`, `_debug_dumps/`)
- `skills/lollms_tool_calling/SKILL.md` — the tool-call wire format and the
  dispatcher's error envelope (what the harness tells *you* on a bad call)
- `skills/lollms_skills/SKILL.md` — `SKILL.md` frontmatter, visibility tiers,
  references layout
