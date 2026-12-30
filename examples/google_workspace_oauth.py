
"""Deployer-managed Google OAuth 2.0 helper (3-legged, browser consent).

Implements the *deployer-managed* pattern: the instance operator registers ONE
OAuth 2.0 **Web Client** in their own GCP project and injects its credentials
via environment variables; each end user then authorizes their own Google
Workspace account through the standard 3-legged consent flow.

Environment variables (deployment-wide, owned by the operator — never per user):

    GOOGLE_CLIENT_ID        Public client id          (required)
    GOOGLE_CLIENT_SECRET    Client secret             (required)
    GOOGLE_REDIRECT_URI     Registered callback URL   (required)
    GOOGLE_MCP_SCOPES       Optional space-separated scope override

The helper is deliberately dependency-free (stdlib only: ``urllib``, ``http.server``,
``secrets``, ``webbrowser``, ``json``) so the example runs on a bare Python install.

Security properties (see docs/SECRETS_AND_SECURED_MCP.md §8 checklist):

* **CSRF**: an unguessable ``state`` is generated per attempt and checked for
  exact string equality on the callback; a mismatch aborts the flow.
* **Identity is never taken from the LLM**: the caller supplies the internal
  ``user_id``; it never travels through tool parameters or JSON-RPC bodies.
* **Revocation**: :func:`revoke_token` calls Google's revocation endpoint and
  :func:`disconnect` is the "Disconnect Account" hook.

Returned tokens are plain strings — the caller is responsible for storing them
in the secret subsystem (:class:`lollms_client.secret_bindings.LollmsSecretBinding`)
and MUST NOT persist or log them anywhere else.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, List, Optional

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

#: Read-only Gmail is enough to fetch the last received messages. Add more
#: Google Workspace scopes here (or override via ``GOOGLE_MCP_SCOPES``).
DEFAULT_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/userinfo.email",
]


class OAuthError(RuntimeError):
    """Raised when the Google OAuth flow fails."""


@dataclass
class OAuthConfig:
    """Deployment-wide OAuth client settings read from the environment."""

    client_id: str
    client_secret: str
    redirect_uri: str
    scopes: List[str] = field(default_factory=lambda: list(DEFAULT_SCOPES))

    @classmethod
    def from_env(cls, env: Dict[str, str]) -> "OAuthConfig":
        missing = [
            name
            for name in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI")
            if not env.get(name)
        ]
        if missing:
            raise OAuthError(
                "Missing required deployment environment variable(s): "
                + ", ".join(missing)
            )
        raw_scopes = (env.get("GOOGLE_MCP_SCOPES") or "").strip()
        scopes = raw_scopes.split() if raw_scopes else list(DEFAULT_SCOPES)
        return cls(
            client_id=env["GOOGLE_CLIENT_ID"],
            client_secret=env["GOOGLE_CLIENT_SECRET"],
            redirect_uri=env["GOOGLE_REDIRECT_URI"],
            scopes=scopes,
        )


@dataclass
class TokenSet:
    """The token material handed to the secret subsystem by the caller."""

    access_token: str
    refresh_token: Optional[str]
    expires_at: float  # UTC epoch seconds
    scopes: List[str]
    token_type: str = "Bearer"
    email: Optional[str] = None


def build_authorization_url(config: OAuthConfig, state: str) -> str:
    """Build the 3-legged consent URL (offline access + forced consent)."""
    params = {
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "response_type": "code",
        "scope": " ".join(config.scopes),
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
        "state": state,
    }
    return f"{AUTH_URL}?{urllib.parse.urlencode(params)}"


def _post_form(url: str, data: Dict[str, str]) -> Dict[str, object]:
    """POST an ``application/x-www-form-urlencoded`` payload, returning JSON."""
    body = urllib.parse.urlencode(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        detail = exc.read().decode("utf-8", errors="replace")
        raise OAuthError(f"Google token endpoint error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network path
        raise OAuthError(f"Could not reach Google: {exc.reason}") from exc
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise OAuthError(f"Unexpected non-JSON response: {payload[:200]}") from exc


def exchange_code(config: OAuthConfig, code: str) -> TokenSet:
    """Exchange an authorization code for an access/refresh token pair."""
    raw = _post_form(
        TOKEN_URL,
        {
            "code": code,
            "client_id": config.client_id,
            "client_secret": config.client_secret,
            "redirect_uri": config.redirect_uri,
            "grant_type": "authorization_code",
        },
    )
    if "access_token" not in raw:
        raise OAuthError(f"No access_token in token response: {raw}")
    expires_in = int(raw.get("expires_in", 3600))
    granted = str(raw.get("scope", "")).split() or list(config.scopes)
    return TokenSet(
        access_token=str(raw["access_token"]),
        refresh_token=raw.get("refresh_token"),  # type: ignore[arg-type]
        expires_at=time.time() + expires_in,
        scopes=granted,
        token_type=str(raw.get("token_type", "Bearer")),
    )


def refresh_access_token(config: OAuthConfig, refresh_token: str) -> TokenSet:
    """Use a refresh token to obtain a fresh access token."""
    raw = _post_form(
        TOKEN_URL,
        {
            "refresh_token": refresh_token,
            "client_id": config.client_id,
            "client_secret": config.client_secret,
            "grant_type": "refresh_token",
        },
    )
    if "access_token" not in raw:
        raise OAuthError(f"No access_token in refresh response: {raw}")
    return TokenSet(
        access_token=str(raw["access_token"]),
        refresh_token=refresh_token,
        expires_at=time.time() + int(raw.get("expires_in", 3600)),
        scopes=str(raw.get("scope", "")).split(),
        token_type=str(raw.get("token_type", "Bearer")),
    )


def fetch_user_email(access_token: str) -> Optional[str]:
    """Best-effort: read the authorised account's e-mail (never logs the token)."""
    req = urllib.request.Request(
        USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8")).get("email")
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        return None


def revoke_token(token: str) -> None:
    """Revoke a token at Google (used by the "Disconnect Account" flow)."""
    try:
        _post_form(REVOKE_URL, {"token": token})
    except OAuthError:
        # A revocation failure must not block the local purge of the records.
        pass


class _CallbackHandler(BaseHTTPRequestHandler):
    """Captures ``?code=`` / ``?error=`` on the redirect URI path."""

    expected_path: str = "/oauth/google/callback"
    expected_state: str = ""
    result: Dict[str, Optional[str]] = {}

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        if parsed.path != self.expected_path:
            self.send_response(404)
            self.end_headers()
            return

        error = (query.get("error") or [None])[0]
        code = (query.get("code") or [None])[0]
        state = (query.get("state") or [None])[0]

        if error:
            self.__class__.result = {"error": error, "code": None}
        elif state != self.expected_state:
            # CSRF / cross-account-linking guard.
            self.__class__.result = {
                "error": "state_mismatch: could not verify the authorization request.",
                "code": None,
            }
        else:
            self.__class__.result = {"error": None, "code": code}

        body = (
            "<html><body><h3>Authorization received.</h3>"
            "<p>You can close this tab and return to the terminal.</p></body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return  # keep the terminal output clean


def run_consent_flow(
    config: OAuthConfig,
    *,
    open_browser: bool = True,
    timeout_seconds: int = 300,
) -> TokenSet:
    """Run the full browser consent flow and return the resulting tokens.

    Starts a short-lived local callback server on the redirect URI's host/port
    (so ``GOOGLE_REDIRECT_URI`` must point at ``http://localhost:<port>/…`` for
    the local flow; a public HTTPS callback is used by the hosted variant),
    opens the consent page and waits for the redirect.
    """
    parsed = urllib.parse.urlparse(config.redirect_uri)
    if parsed.scheme != "http" or not parsed.hostname:
        raise OAuthError(
            "The interactive example needs an http://localhost:... GOOGLE_REDIRECT_URI "
            "so it can host the local callback listener. Hosted deployments handle the "
            "callback in their own web server and call exchange_code() directly."
        )
    port = parsed.port or 80

    state = secrets.token_urlsafe(32)
    _CallbackHandler.expected_path = parsed.path or "/"
    _CallbackHandler.expected_state = state
    _CallbackHandler.result = {}

    server = HTTPServer((parsed.hostname, port), _CallbackHandler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()

    auth_url = build_authorization_url(config, state)
    print("\nOpen this URL in your browser to authorize access:\n")
    print(auth_url)
    print()
    if open_browser:
        try:
            webbrowser.open(auth_url, new=2)
        except Exception:
            pass  # the URL is printed above; the user can open it manually

    thread.join(timeout=timeout_seconds)
    server.server_close()

    result = _CallbackHandler.result
    if not result:
        raise OAuthError("Timed out waiting for the OAuth callback.")
    if result.get("error"):
        raise OAuthError(f"Authorization failed: {result['error']}")
    code = result.get("code")
    if not code:
        raise OAuthError("Callback contained no authorization code.")

    tokens = exchange_code(config, code)
    tokens.email = fetch_user_email(tokens.access_token)
    return tokens
