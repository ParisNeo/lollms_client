
# Google Workspace OAuth + Secrets + Gmail MCP

Deployer-managed OAuth for a self-hosted agent: **one OAuth 2.0 Web Client per
deployment**, **per-user consent** in the browser, **tokens stored in the secret
subsystem**, and a **Google-hosted Workspace MCP endpoint** authenticated from
that secret profile at call time.

Reference implementation: `examples/google_workspace_oauth.py` +
`examples/gmail_mcp_secrets_agent_example.py`.

---

## 1. What this solves

| Concern | How it is addressed |
|---|---|
| No OAuth secrets in source/packages | The operator injects one Web Client via env vars; the library ships none. |
| Quota / blast-radius isolation | Rate limits, billing and revocation stay inside the operator's GCP project. |
| Per-user account isolation | Every user authorizes their own Google account; tokens are keyed per internal `user_id`. |
| No credential in prompts/logs/config | Only `SecretRef` pointers exist anywhere in config; the value is resolved inside the transport layer at call time. |

The flow is the **3-legged authorization code** flow:

```
operator .env  →  browser consent (user)  →  code → tokens  →  secret binding
                                                                    │
                              MCP call  ←  Authorization: Bearer  ←┘ (resolved at call time)
```

---

## 2. Deployment environment (operator-owned)

One OAuth 2.0 **Web application** credential per deployment, created in the
operator's GCP project with *"Use this client for an AI-powered agent"* enabled.

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_CLIENT_ID` | yes | Public id of the instance's OAuth Web Client. |
| `GOOGLE_CLIENT_SECRET` | yes | Client secret — a runtime secret, never committed. |
| `GOOGLE_REDIRECT_URI` | yes | Fully qualified callback URL registered in the GCP console. For the bundled interactive example it must be `http://localhost:<port>/…` so the helper can host the callback listener. |
| `GOOGLE_MCP_SCOPES` | no | Space-separated scope override; defaults to `gmail.readonly` + `userinfo.email`. |

Enable the target APIs in the project, e.g. for Gmail:
`gmail.googleapis.com` **and** `gmailmcp.googleapis.com`.

---

## 3. The interactive helper (`examples/google_workspace_oauth.py`)

Stdlib-only (no third-party dependency) — `urllib`, `http.server`, `secrets`,
`webbrowser`, `json`.

| API | Purpose |
|---|---|
| `OAuthConfig.from_env(env)` | Validates the three required env vars and builds the scope list. |
| `build_authorization_url(config, state)` | Consent URL with `access_type=offline`, `prompt=consent` and the CSRF `state`. |
| `run_consent_flow(config, open_browser=True)` | Starts a short-lived `HTTPServer` on the redirect URI, opens the browser, waits for `?code=`, verifies `state`, exchanges the code. |
| `exchange_code(config, code)` | `authorization_code` grant → `TokenSet(access_token, refresh_token, expires_at, scopes)`. |
| `refresh_access_token(config, refresh_token)` | `refresh_token` grant → fresh `TokenSet`. |
| `fetch_user_email(access_token)` | Best-effort `userinfo` read for the account's e-mail. |
| `revoke_token(token)` | `POST https://oauth2.googleapis.com/revoke` for the disconnect flow. |

`TokenSet` is plain material returned to the caller — the caller must place it
in the secret subsystem and nowhere else.

> **Hosted deployments** (public HTTPS callback) skip `run_consent_flow`: your
> own web server handles the redirect and calls `exchange_code()` directly.

---

## 4. Storing the tokens (secret binding)

The example uses the **`secrets` modality** with the encrypted `vault_file`
backend by default. Tokens are stored as secret **references**:

| Secret ref key | Content |
|---|---|
| `mcp:gmail:access_token` | short-lived bearer token |
| `mcp:gmail:refresh_token` | long-lived refresh token |
| `mcp:gmail:expires_at` | UTC epoch seconds of expiry |
| `mcp:gmail:scopes` | space-delimited granted scopes |
| `mcp:gmail:account_email` | authorised account e-mail |

A `SecretProfile` named `gmail-user` carries the **MCP mapping invariant** — the
matrix links the MCP server id to the secret ref that authenticates it:

```python
LollmsClient(
    lazy_modalities=["secrets"],
    secret_binding_profiles={
        "vault": {
            "binding_name": "vault_file",
            "binding_config": {
                "vault_path": "...",          # default: <data>/secrets/vault.bin
                "profiles": {
                    "gmail-user": {
                        "mcp_matrix": {"gmail": "mcp:gmail:access_token"},
                        "extra": {"header": "Authorization"},
                    }
                },
            },
        }
    },
    secret_model_profiles={
        "gmail-secrets": {
            "binding_profile_name": "vault",
            "model_name": "gmail-user",
            "is_default": True,
        }
    },
)
```

The vault starts **locked**; `binding.unlock(passphrase=...)` (or a terminal
prompt when no passphrase is passed) opens it for the duration of the run.

Writing tokens:

```python
from lollms_client.secret_bindings import SecretRef

binding.set_secret(SecretRef.parse("mcp:gmail:access_token"), tokens.access_token)
```

The value lives only in the vault. Everything else — config, logs, the model's
context — sees the pointer.

---

## 5. Calling the Gmail MCP

Declare the Google-hosted endpoint as an HTTP MCP server with a **reference-only**
auth config:

```python
client = LollmsClient(
    tools_binding_name="mcp",
    tools_binding_config={
        "servers": [
            {
                "alias": "gmail",
                "type": "http",
                "url": "https://gmailmcp.googleapis.com/mcp/v1self",
                "auth_config": {"profile": "gmail-user"},
            }
        ]
    },
)
client.tools.set_ambient_identity(
    security_profile="gmail-user", secret_binding=secret_binding
)
```

* `auth_config={"profile": "gmail-user"}` → the credential is resolved through
  the profile's `mcp_matrix` **at call time** and injected as
  `Authorization: Bearer <token>` inside the transport layer only.
* `set_ambient_identity(...)` supplies the profile + secret binding for
  discovery (`list_tools()` runs before any per-call `env` exists).
* `/mcp/v1self` is the elicitation-free variant — recommended for automated
  clients that cannot render forms.

Fetch the last 15 received messages:

```python
tools = client.tools.list_tools()
# Tool names are `<server_alias>::<tool>` — e.g. "gmail::messages_list".
raw = client.tools.execute_tool("gmail::messages_list", {"maxResults": 15, "query": "in:inbox"})
```

`execute_tool` returns `{"output": ...}` (or `{"error": ...}`); the example
unwraps it and, when the server returns bare ids, calls the matching `messages_get`
tool for headers/snippet.

### Supported Google Workspace MCP endpoints

| Service | Endpoint | Enabled APIs |
|---|---|---|
| Gmail | `https://gmailmcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `gmail.googleapis.com`, `gmailmcp.googleapis.com` |
| Drive | `https://drivemcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `drive.googleapis.com`, `drivemcp.googleapis.com` |
| Docs | `https://docsmcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `docs.googleapis.com`, `docsmcp.googleapis.com` |
| Sheets | `https://sheetsmcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `sheets.googleapis.com`, `sheetsmcp.googleapis.com` |
| Slides | `https://slidesmcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `slides.googleapis.com`, `slidesmcp.googleapis.com` |
| Calendar | `https://calendarmcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `calendar-json.googleapis.com`, `calendarmcp.googleapis.com` |
| Chat | `https://chatmcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `chat.googleapis.com`, `chatmcp.googleapis.com` (write ops need a Chat app) |
| Tasks | `https://tasksmcp.googleapis.com/mcp/v1` (and `/mcp/v1self`) | `tasksmcp.googleapis.com` |
| People | `https://people.googleapis.com/mcp/v1` | `people.googleapis.com` (no `/v1self`) |

---

## 6. Running the example

```powershell
$env:GOOGLE_CLIENT_ID = "123456789-abcdef.apps.googleusercontent.com"
$env:GOOGLE_CLIENT_SECRET = "GOCSPX-..."
$env:GOOGLE_REDIRECT_URI = "http://localhost:8765/oauth/google/callback"
$env:LOLLMS_SECRET_VAULT_PATH = "$HOME/.lollms/secrets/vault.bin"   # optional
python examples/gmail_mcp_secrets_agent_example.py
```

The script: unlocks the vault (passphrase prompt or `LOLLMS_VAULT_PASSPHRASE`),
refreshes a stored token when still valid otherwise opens the browser consent,
stores the tokens, lists the Gmail MCP tools, fetches the last 15 received
messages and prints subject / from / date / snippet. It re-locks the vault on
exit.

---

## 7. Token lifecycle

* **Refresh-before-use**: a stored `expires_at` in the future reuses the
  access token; otherwise the refresh token is exchanged for a new one and the
  stored values are updated.
* **Revocation (`invalid_grant`)**: on a 401 with `invalid_grant`, drop the
  local records and drive the UI into a "Reconnection Required" state — never
  retry with the dead token.
* **Disconnect**: `disconnect_account(binding)` revokes both tokens at Google
  and deletes the five refs (the example's `disconnect_account` helper).

---

## 8. Security checklist

* **CSRF**: random `state` generated per attempt, exact-match validated on the
  callback (`run_consent_flow` aborts on mismatch).
* **Identity from the session, never the LLM**: the internal `user_id` is
  supplied by the host (SSO / session middleware); it is never accepted from a
  tool parameter or JSON-RPC body.
* **Reference-only auth**: never put literal credentials in `auth_config`; the
  MCP binding refuses credential-looking literals unless
  `allow_inline_secret=True`.
* **Redaction**: `TransportInjection.__repr__` is redacted by construction, so
  an accidental `print()` cannot leak a token.
* **Defensive agent posture**: prefer draft operations in Gmail, avoid
  unconfirmed Drive deletions/sharing, and use `/mcp/v1self` when the client
  cannot elicit input. Google permanently blocks third-party deletions anyway.
* **Verification requirement**: open sign-ups from arbitrary `@gmail.com`
  accounts trigger Google's third-party app verification / CASA assessment for
  restricted scopes — keep deployments internal (Workspace domain "Internal"
  status) or restrict to explicit Test Users.

---

## 9. Related documentation

* `docs/SECRETS_AND_SECURED_MCP.md` — secret subsystem, `SecretRef` /
  `SecretProfile` / `TransportInjection`, tenant isolation, MCP auth contract.
* `docs/UNIVERSAL_MODEL_PROFILES.md` §8.10 — `secrets` as a profile modality.
* `docs/MULTI_USER_ARCHITECTURE.md` — per-identity secret profiles and MCP
  session isolation.
