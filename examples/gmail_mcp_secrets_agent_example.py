
"""Connect a user agent to a Gmail account and read the last 15 received emails.

End-to-end demo of the *deployer-managed OAuth* + *secret subsystem* + *MCP* chain:

    1. Deployment operator exports GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET /
       GOOGLE_REDIRECT_URI (one OAuth Web Client for the whole instance).
    2. The agent opens the browser for the 3-legged consent of the END USER's
       own Google account (CSRF-protected ``state``).
    3. The authorization code is exchanged for tokens, and the tokens are stored
       into the **currently configured secret binding** (``vault_file`` by
       default — encrypted AES-256-GCM vault) as secret refs, never in config.
    4. A secret ``SecretProfile`` (``gmail-user``) maps the ``gmail`` MCP server
       id to those refs, and the MCP binding is declared with
       ``auth_config={"profile": "gmail-user"}`` so the Authorization header is
       resolved *at call time*, inside the transport layer only.
    5. The Gmail Google-hosted MCP endpoint is queried for the last 15 received
       messages, and the result is listed.

Run::

    set GOOGLE_CLIENT_ID=...apps.googleusercontent.com
    set GOOGLE_CLIENT_SECRET=GOCSPX-...
    set GOOGLE_REDIRECT_URI=http://localhost:8765/oauth/google/callback
    python examples/gmail_mcp_secrets_agent_example.py

The OAuth client must be a **Web application** credential with
"Use this client for an AI-powered agent" enabled, and the Gmail APIs
(``gmail.googleapis.com`` + ``gmailmcp.googleapis.com``) enabled in the project.
"""

from __future__ import annotations

import os
import sys
import time
import getpass
from pathlib import Path
from typing import Any, Dict, List

# Make the sibling helper importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from google_workspace_oauth import (  # noqa: E402
    OAuthConfig,
    OAuthError,
    TokenSet,
    refresh_access_token,
    revoke_token,
    run_consent_flow,
)

from lollms_client import LollmsClient  # noqa: E402
from lollms_client.secret_bindings import SecretRef, SecretProfile  # noqa: E402

# ── Configuration constants ──────────────────────────────────────────────────

#: Internal account identity. In a real app this comes from your authenticated
#: HTTP session / SSO — NEVER from an LLM tool parameter or a JSON-RPC body.
USER_ID = os.environ.get("LOLLMS_DEMO_USER_ID", "usr_01")

#: Secret-profile name and MCP server alias used throughout the example.
SECRET_PROFILE = "gmail-user"
MCP_SERVER_ALIAS = "gmail"

#: Secret reference keys holding the per-user token material.
REF_ACCESS_TOKEN = "mcp:gmail:access_token"
REF_REFRESH_TOKEN = "mcp:gmail:refresh_token"
REF_EXPIRES_AT = "mcp:gmail:expires_at"
REF_SCOPES = "mcp:gmail:scopes"
REF_EMAIL = "mcp:gmail:account_email"

#: Google-hosted Gmail MCP endpoint. ``/mcp/v1self`` is the elicitation-free
#: variant recommended for automated clients that cannot render forms.
GMAIL_MCP_URL = "https://gmailmcp.googleapis.com/mcp/v1self"

#: Number of most-recent received messages to fetch.
EMAIL_COUNT = 15


# ── Secrets binding setup ────────────────────────────────────────────────────


def build_client() -> LollmsClient:
    """Build a client whose *secrets* modality uses the vault_file backend.

    The vault starts locked; it is unlocked in :func:`ensure_unlocked_secrets`.
    A ``gmail-user`` SecretProfile is registered with an ``mcp_matrix`` mapping
    the ``gmail`` MCP server id to the access-token secret reference.
    """
    return LollmsClient(
        lazy_modalities=["secrets"],
        secret_binding_profiles={
            "vault": {
                "binding_name": "vault_file",
                "binding_config": {
                    # Default location when omitted: <lollms_data_folder>/secrets/vault.bin
                    "vault_path": os.environ.get("LOLLMS_SECRET_VAULT_PATH", ""),
                    "profiles": {
                        SECRET_PROFILE: {
                            "mcp_matrix": {
                                # The transport resolves this to `Authorization: Bearer <token>`
                                MCP_SERVER_ALIAS: REF_ACCESS_TOKEN,
                            },
                            "extra": {"header": "Authorization"},
                        }
                    },
                },
            }
        },
        secret_model_profiles={
            "gmail-secrets": {
                "binding_profile_name": "vault",
                "model_name": SECRET_PROFILE,
                "is_default": True,
            }
        },
    )


def ensure_unlocked_secrets(client: LollmsClient) -> Any:
    """Mount the secrets binding lazily and unlock the vault (passphrase)."""
    if not client.ensure_secrets("gmail-secrets"):
        raise RuntimeError("Could not mount the secrets binding.")
    binding = client.secrets
    if binding is None:
        raise RuntimeError("Secrets binding is not available.")

    if getattr(binding, "is_locked", False):
        passphrase = os.environ.get("LOLLMS_VAULT_PASSPHRASE")
        if not passphrase:
            passphrase = getpass.getpass("Vault passphrase: ")
        if not binding.unlock(passphrase=passphrase):
            raise RuntimeError("Failed to unlock the secret vault.")
    return binding


def store_tokens(binding: Any, tokens: TokenSet) -> None:
    """Persist the OAuth token set into the secret binding (values never logged)."""
    binding.set_secret(SecretRef.parse(REF_ACCESS_TOKEN), tokens.access_token)
    if tokens.refresh_token:
        binding.set_secret(SecretRef.parse(REF_REFRESH_TOKEN), tokens.refresh_token)
    binding.set_secret(SecretRef.parse(REF_EXPIRES_AT), str(tokens.expires_at))
    binding.set_secret(SecretRef.parse(REF_SCOPES), " ".join(tokens.scopes))
    if tokens.email:
        binding.set_secret(SecretRef.parse(REF_EMAIL), tokens.email)


def load_refresh_token(binding: Any) -> str:
    """Read only the refresh token from the secret binding."""
    return binding.get_secret(SecretRef.parse(REF_REFRESH_TOKEN)) or ""


def disconnect_account(binding: Any) -> None:
    """'Disconnect Account' hook: revoke at Google and purge local records."""
    access = binding.get_secret(SecretRef.parse(REF_ACCESS_TOKEN))
    refresh = binding.get_secret(SecretRef.parse(REF_REFRESH_TOKEN))
    if access:
        revoke_token(access)
    if refresh:
        revoke_token(refresh)
    for ref_key in (
        REF_ACCESS_TOKEN,
        REF_REFRESH_TOKEN,
        REF_EXPIRES_AT,
        REF_SCOPES,
        REF_EMAIL,
    ):
        binding.delete_secret(SecretRef.parse(ref_key))
    print("Disconnected: Google tokens revoked and local records purged.")


# ── OAuth flow ───────────────────────────────────────────────────────────────


def obtain_tokens(config: OAuthConfig, binding: Any) -> TokenSet:
    """Refresh a stored token when still valid, otherwise run the browser flow."""
    refresh_token = load_refresh_token(binding)
    expires_at_raw = binding.get_secret(SecretRef.parse(REF_EXPIRES_AT))
    if refresh_token and expires_at_raw:
        try:
            expires_at = float(expires_at_raw)
        except ValueError:
            expires_at = 0.0
        if expires_at > time.time() + 60:
            # A fresh token is already stored; keep the previous access token.
            access = binding.get_secret(SecretRef.parse(REF_ACCESS_TOKEN))
            if access:
                scopes = (binding.get_secret(SecretRef.parse(REF_SCOPES)) or "").split()
                return TokenSet(
                    access_token=access,
                    refresh_token=refresh_token,
                    expires_at=expires_at,
                    scopes=scopes,
                    email=binding.get_secret(SecretRef.parse(REF_EMAIL)),
                )
        try:
            tokens = refresh_access_token(config, refresh_token)
            store_tokens(binding, tokens)
            print("Stored OAuth token refreshed.")
            return tokens
        except OAuthError as exc:
            print(f"Refresh failed ({exc}); falling back to a new consent flow.")

    print("Opening the browser for Google account consent…")
    tokens = run_consent_flow(config)
    store_tokens(binding, tokens)
    print(
        f"Authorized {tokens.email or 'Google account'} — tokens stored in the "
        "secret vault (values are never printed)."
    )
    return tokens


# ── Gmail MCP ────────────────────────────────────────────────────────────────


def _first_present(mapping: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


def _decode_tool_output(result: Dict[str, Any]) -> Dict[str, Any]:
    """Unwrap the ``{"output": ...}`` envelope returned by ``execute_tool``."""
    output = result.get("output", result)
    if isinstance(output, str):
        import json

        try:
            return json.loads(output)
        except json.JSONDecodeError:
            return {"raw": output}
    return output if isinstance(output, dict) else {"raw": output}


def fetch_last_emails(
    binding: Any, count: int = EMAIL_COUNT
) -> List[Dict[str, Any]]:
    """Query the Gmail MCP for the last ``count`` received messages.

    The MCP binding authenticates with the ``gmail-user`` secret profile, so no
    token ever appears in this function's arguments or in the request payload.
    """
    client = LollmsClient(
        tools_binding_name="mcp",
        tools_binding_config={
            "servers": [
                {
                    "alias": MCP_SERVER_ALIAS,
                    "type": "http",
                    "url": GMAIL_MCP_URL,
                    # Reference-only auth: resolved at call time from the secret
                    # profile's mcp_matrix → Authorization: Bearer <token>.
                    "auth_config": {"profile": SECRET_PROFILE},
                }
            ]
        },
    )
    # Push the discovery identity so list_tools() can authenticate too.
    client.tools.set_ambient_identity(
        security_profile=SECRET_PROFILE, secret_binding=binding
    )

    tools = client.tools.list_tools() or []
    print(f"Gmail MCP exposes {len(tools)} tool(s):")
    for tool in tools:
        print("  •", tool.get("name"))

    # Gmail's hosted MCP exposes `messages.list` / `search_messages`. Prefer the
    # list tool; fall back to a search for anything in the inbox.
    list_tool = next(
        (t for t in tools if str(t.get("name", "")).endswith("messages_list")),
        None,
    ) or next(
        (t for t in tools if "list" in str(t.get("name", "")).lower() and "message" in str(t.get("name", "")).lower()),
        None,
    )
    if list_tool is None:
        raise RuntimeError(
            "Gmail MCP did not expose a message-listing tool. Tools seen: "
            + ", ".join(str(t.get("name")) for t in tools)
        )

    tool_name = str(list_tool["name"])
    query_params: Dict[str, Any] = {"maxResults": count}
    # Some implementations expose `query`/`q`; keep an inbox filter when present.
    schema = list_tool.get("inputSchema") or {}
    properties = (schema.get("properties") or {}) if isinstance(schema, dict) else {}
    if "query" in properties:
        query_params["query"] = "in:inbox"
    elif "q" in properties:
        query_params["q"] = "in:inbox"

    raw = client.tools.execute_tool(tool_name, query_params)
    if raw.get("error"):
        raise RuntimeError(f"Gmail MCP call failed: {raw['error']}")

    payload = _decode_tool_output(raw)
    messages = _first_present(payload, "messages", "items", "results", default=[])
    if not isinstance(messages, list):
        messages = []

    # Some servers return only ids; ask for each message's headers when needed.
    detailed: List[Dict[str, Any]] = []
    get_tool = next(
        (t for t in tools if str(t.get("name", "")).endswith("messages_get")),
        None,
    )
    for msg in messages[:count]:
        if isinstance(msg, dict) and (
            msg.get("snippet") or msg.get("payload") or msg.get("subject")
        ):
            detailed.append(msg)
            continue
        message_id = msg.get("id") if isinstance(msg, dict) else msg
        if not message_id or get_tool is None:
            detailed.append(msg if isinstance(msg, dict) else {"id": message_id})
            continue
        try:
            one = client.tools.execute_tool(
                str(get_tool["name"]),
                {"id": message_id, "format": "metadata"},
            )
            detailed.append(_decode_tool_output(one))
        except Exception as exc:  # keep going; one bad message must not break the list
            detailed.append({"id": message_id, "error": str(exc)})

    return detailed


def _header(msg: Dict[str, Any], name: str) -> str:
    """Extract a header (Subject/From/Date) from a Gmail-shaped message dict."""
    headers = (
        (msg.get("payload") or {}).get("headers")
        if isinstance(msg.get("payload"), dict)
        else None
    )
    for header in headers or []:
        if str(header.get("name", "")).lower() == name.lower():
            return str(header.get("value", ""))
    return str(msg.get(name, "") or "")


def print_emails(emails: List[Dict[str, Any]]) -> None:
    """Print a compact summary of the fetched messages."""
    if not emails:
        print("No received emails found in the last window.")
        return
    print(f"\n── Last {len(emails)} received email(s) ──")
    for index, msg in enumerate(emails, 1):
        subject = _header(msg, "Subject") or msg.get("subject") or "(no subject)"
        sender = _header(msg, "From") or msg.get("from") or "(unknown sender)"
        date = _header(msg, "Date") or msg.get("date") or ""
        snippet = msg.get("snippet") or ""
        print(f"{index:2}. {subject}")
        print(f"    From: {sender}")
        if date:
            print(f"    Date: {date}")
        if snippet:
            print(f"    {snippet[:120]}")


# ── Entry point ──────────────────────────────────────────────────────────────


def main() -> int:
    try:
        config = OAuthConfig.from_env(dict(os.environ))
    except OAuthError as exc:
        print(f"Configuration error: {exc}")
        print(
            "\nSet GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET and GOOGLE_REDIRECT_URI "
            "(see the module docstring)."
        )
        return 1

    client = build_client()
    binding = ensure_unlocked_secrets(client)

    try:
        obtain_tokens(config, binding)
        emails = fetch_last_emails(binding, EMAIL_COUNT)
        print_emails(emails)
    except (OAuthError, RuntimeError) as exc:
        print(f"\nError: {exc}")
        return 1
    finally:
        # Keep the vault unlocked only for the duration of the demo.
        try:
            if getattr(binding, "is_locked", False) is False:
                binding.lock()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
