
# Memory Areas & Multi-User Isolation

> **Status:** normative contract · **Owner:** ParisNeo · **Scope:** `lollms_discussion`, `lollms_personality`, drone apps
> **See also:** [`MULTI_USER_ARCHITECTURE.md`](./MULTI_USER_ARCHITECTURE.md) · [`DRONES.md`](./DRONES.md) · [`SECRETS_AND_SECURED_MCP.md`](./SECRETS_AND_SECURED_MCP.md)

Every agent built on `lollms_client` — a `LollmsDiscussion`, a `LollmsPersonality`, or a drone app —
keeps **three separate memory areas**. Each area holds a *different kind of fact* and they must
**never be mingled**. When the host application is multi-user, the **USER** area is further
partitioned **per user**, and the host is responsible for routing it to the right user.

---

## 1. The three areas

| Area (scope) | Path | Holds | Must NEVER hold |
| :--- | :--- | :--- | :--- |
| **user** (`global`) | `~/.lollms/lollms_client/users/<user-slug>/memory/global_memory.db` (multi-user)<br>`~/.lollms/lollms_client/memory/global_memory.db` (single-user / shared) | Who the **human** is: name, identity, language, preferences, working style, tooling habits. Cross-project. | Project conventions, build/test commands, repo structure. |
| **personality** | the personality's own store (handbag DB when attached), else `~/.lollms/lollms_client/memory/personality_<slug>.db` | A **persona's** accumulated experience: strategies that worked, behaviour rules to keep. | User identity, project facts. |
| **project** | `<workspace>/.lollms/lollms_code/episodic_memory.db` | Durable facts about **THIS project**: conventions, build/test commands, structure, decisions, constraints. | The user's personal identity. |

The machine-readable contract lives in `lollms_tiered_memory.SCOPE_CONTRACTS` and is injected into the
system prompt by `build_finding_instructions()` together with the **routing rule**:

> Before persisting, decide WHICH AREA OWNS THE FACT. One fact, one area only. Never copy a fact into
> another area. A user preference → `user`; a project convention → `project`; a persona lesson →
> `personality`.

The automatic consolidation pass (`_project_episodic_consolidation` in `lollms_personality`) classifies
each candidate fact with an explicit `scope` and writes it to that area only.

---

## 2. Single-user apps (default)

Nothing to do. Without a `user_id`, USER memories go to the single shared file
`~/.lollms/lollms_client/memory/global_memory.db`. This is the correct behaviour for the local
drones (`lollms-code`, `lollms-shell`, `lollms-bot` in single-user mode, `lollms-forge`).

```python
from lollms_client import LollmsDiscussion

disc = LollmsDiscussion.create_new(lollms_client=client, workspace_path="./myproject")

disc.remember_user("The user prefers terse answers.")     # → user area
disc.remember_project("Tests run via `pytest -q`.")       # → project area
```

---

## 3. Multi-user hosts — routing the USER area

`lollms_client` is **agnostic to your user model**. It does not authenticate anyone and does not read a
user id from a request body. The same philosophy as `TenantContext` for secrets applies:

> **Host contract (normative):** the host MUST validate the caller's identity with a strong authority
> (session cookie, signed JWT, reverse-proxy identity, …) **before** passing `user_id` here. Never pass a
> value taken from an unverified request field.

Once the identity is verified, three ways to route it:

### 3.1 At construction

```python
disc = LollmsDiscussion.create_new(
    lollms_client=client,
    workspace_path="./myproject",
    user_id="alice@example.com",        # ← verified identity
    strict_user_isolation=True,          # ← refuse USER memory without a user_id
)
```

### 3.2 At runtime — `set_user_id()`

Useful when one long-lived discussion object serves successive requests from different users (e.g. a
FastAPI endpoint reusing a discussion):

```python
disc.set_user_id(current_user.id)       # verified by your auth middleware
...                                      # USER memory now hits this user's isolated DB
disc.set_user_id(None)                   # back to the shared store (or refuse in strict mode)
```

### 3.3 From the personality

```python
personality = LollmsPersonality.from_handbag(handbag_path, lollms_client=client)
personality.user_id = current_user.id    # or personality.set_user_id(current_user.id)
```

### What gets isolated — and what does not

| Area | Per-user? | Why |
| :--- | :--- | :--- |
| **user** | **YES** — one database per `user_id` under `users/<slug>/` | private to that human |
| **project** | **NO** — shared by the workspace | it describes the project, not the person |
| **personality** | **NO** — the persona's own store | it describes the persona, not the person |

Isolation is enforced by **separate files on disk**: `users/<slug>/memory/global_memory.db` where
`<slug>` is `<sanitized id>-<sha256 prefix>`. Two different `user_id`s can never see each other's
USER memories — a wrong id can only open the wrong folder, never read across.

---

## 4. Strict mode (`strict_user_isolation=True`)

When a host is multi-user it should turn strict mode on. Then any USER-scope access **without a
`user_id`** is refused with a `PermissionError` instead of silently landing in the shared store:

```python
disc.remember_user("The user prefers vim.")   # PermissionError when strict & no user_id
```

```
USER memory access refused: strict_user_isolation is on and no user_id was set on this discussion.
Call discussion.set_user_id(<verified id>) or construct it with user_id=… .
```

Single-user hosts leave it `False` and get a one-time warning if they touch USER memory without a
user id.

---

## 5. Reading and forgetting

The three areas can be listed and selectively deleted through one API:

```python
entries = personality.list_memories()     # each: {"index", "source": "user"|"personality"|"project", "id", …}
personality.forget_memories([entries[0]]) # deletes from the right area only
personality.wipe_all_memories()           # nuclear option (all areas)
```

In a multi-user host, each request gets a façade pointed at the caller (via `set_user_id`), so
`list_memories()` only ever returns **that user's** USER memories plus the shared project/personality
ones.

In `lollms-code` the same is available interactively:

```
/forget            # numbered list, tagged  U = user · P = personality · J = project
/forget 2 5        # forget those entries
/forget all        # wipe everything (asks for CONFIRM WIPE)
```

---

## 6. Building a multi-user host — checklist

1. **Authenticate** the caller with your own authority (never trust the request body).
2. Construct the discussion/personality with `user_id=<verified id>` **and**
   `strict_user_isolation=True`, or call `set_user_id(<verified id>)` per request.
3. Keep `workspace_path` **per project** and make sure the project belongs to the caller — the project
   area is shared by every user of that workspace.
4. Never expose `wipe_all_memories()` to end users except behind a deliberate confirm (it clears the
   user's USER store **and** the shared personality store when used on a personality).
5. Store secrets through the secret subsystem (`SECRETS_AND_SECURED_MCP.md`), never in memory.
6. Run `--debug`/logs and confirm USER writes land under
   `~/.lollms/lollms_client/users/<slug>/memory/global_memory.db`.
