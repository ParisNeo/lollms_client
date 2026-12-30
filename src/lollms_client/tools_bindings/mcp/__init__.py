import asyncio
import json
import threading
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from urllib.parse import urlparse

import pipmaster as pm
from lollms_client.lollms_tools_binding import LollmsToolBinding
from ascii_colors import ASCIIColors, trace_exception

try:
    pm.ensure_packages(["mcp==2.3.0", "httpx==0.28.1"])

    from mcp import ClientSession, StdioServerParameters, types
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client
    import httpx
    import httpx2

    MCP_LIBRARY_AVAILABLE = True

except ImportError as e:
    trace_exception(e)
    ASCIIColors.error(
        f"MCPBinding: Critical MCP library components could not be imported: {e}"
    )
    MCP_LIBRARY_AVAILABLE = False
    ClientSession = None
    StdioServerParameters = None
    stdio_client = None
    streamable_http_client = None
    types = None
    httpx = None
    httpx2 = None

BindingName = "MCPBinding"
TOOL_NAME_SEPARATOR = "::"

#: Scope key used when no security profile / tenant is active. Keeps the
#: legacy single-session behaviour intact for callers that never declare one.
_AUTH_SCOPE_DEFAULT = "default"

#: Header names whose literal value is scrutinized for credential-looking
#: content (used by the auth-config safety check).
_AUTH_SENSITIVE_HEADERS = ("authorization", "x-api-key", "cookie", "proxy-authorization")

#: Scope key used when no security profile / tenant is active. Keeps the
#: legacy single-session behaviour intact for callers that never declare one.

class MCPBinding(LollmsToolBinding):
    """
    A unified LollmsToolBinding to connect to multiple Model Context Protocol (MCP) servers.
    Supports both local subprocess servers (stdio) and remote servers (streamable HTTP).
    Tools are namespaced with 'server_alias::tool_name'.

    ENV CONTRACT: compliant with the unified tool runtime (`env`) — the
    dispatch seam calls `execute_tool(tool_name, params, env=env_obj)`.
    `env` is accepted via **kwargs, never forwarded to remote servers, and
    reserved host-injected names are stripped from outgoing arguments.
    An optional per-call timeout can be supplied via `kwargs['timeout']` or
    `env.get_custom('mcp_timeout')`.
    """

    def __init__(self, **kwargs: Any):
        super().__init__(binding_name="mcp")
        self.config = kwargs
        servers_config = kwargs.get("servers", [])

        self._server_configs: Dict[str, Dict[str, Any]] = {}
        # Sessions/stacks/status are keyed by ``(alias, auth_scope)`` so that
        # two personalities using the same MCP server with DIFFERENT secret
        # profiles get genuinely disjoint sessions. ``_discovered_tools_cache``
        # remains alias-keyed (tool schemas are identity-independent).
        self._mcp_sessions: Dict[Tuple[str, str], ClientSession] = {} if MCP_LIBRARY_AVAILABLE else {}
        self._exit_stacks: Dict[Tuple[str, str], AsyncExitStack] = {}
        self._discovered_tools_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._server_locks: Dict[str, threading.Lock] = {}
        self._initialization_status: Dict[Tuple[str, str], bool] = {}
        self._deprecation_warned: set = set()

        # Ambient identity used by DISCOVERY, which runs before any tool call
        # (so no per-call `env` exists yet). The personality pushes these
        # values here on attach / on set_security_profile(). `execute_tool`
        # STILL prefers per-call values from `env` over the ambient ones.
        self._ambient_profile: Optional[str] = None
        self._ambient_tenant: Optional[str] = None
        self._ambient_secret_binding: Optional[Any] = None

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None


        if not MCP_LIBRARY_AVAILABLE:
            ASCIIColors.error(f"{self.binding_name}: Cannot initialize; MCP library components are missing.")
            return

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._start_event_loop, daemon=True, name=f"{self.binding_name}EventLoopThread")
        self._thread.start()
        ASCIIColors.info(f"{self.binding_name}: Event loop thread started.")

        if servers_config:
            for server_data in servers_config:
                if isinstance(server_data, dict):
                    alias = server_data.get("alias")
                    s_type = server_data.get("type", "stdio").lower()
                    if not alias:
                        ASCIIColors.warning(f"{self.binding_name}: Server config missing alias. Skipping.")
                        continue

                    if s_type == "stdio":
                        command = server_data.get("command")
                        if isinstance(command, str):
                            command = command.split()
                        self.add_server(
                            alias=alias,
                            server_type="stdio",
                            command=command,
                            cwd=server_data.get("cwd"),
                            env=server_data.get("env"),
                            auth_config=server_data.get("auth_config", {}),
                        )
                    elif s_type == "http":
                        self.add_server(
                            alias=alias,
                            server_type="http",
                            url=server_data.get("url"),
                            auth_config=server_data.get("auth_config", {}),
                            timeout=server_data.get("timeout", 2.0),
                            allow_inline_secret=bool(server_data.get("allow_inline_secret", False)),
                        )
                    elif s_type == "sse":
                        self.add_server(
                            alias=alias,
                            server_type="http",
                            url=server_data.get("url"),
                            auth_config=server_data.get("auth_config", {}),
                            timeout=server_data.get("timeout", 2.0),
                            allow_inline_secret=bool(server_data.get("allow_inline_secret", False)),
                        )

                    else:
                        ASCIIColors.warning(f"{self.binding_name}: Unknown server type '{s_type}' for alias '{alias}'.")

    def _start_event_loop(self):
        if not self._loop: return
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            if hasattr(asyncio, 'all_tasks'):
                pending = asyncio.all_tasks(self._loop)
            else:
                pending = asyncio.Task.all_tasks(self._loop) # type: ignore

            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

            if self._loop.is_running():
                self._loop.stop()

            if not self._loop.is_closed():
                self._loop.close()
            ASCIIColors.info(f"{self.binding_name}: Asyncio event loop has stopped and closed.")

    def _run_async_task(self, coro, timeout: Optional[float] = None) -> Any:
        if not MCP_LIBRARY_AVAILABLE or not self._loop or not self._loop.is_running() or not self._thread or not self._thread.is_alive():
            raise RuntimeError(f"{self.binding_name}'s event loop is not operational.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise
        except Exception:
            raise

    def add_server(self, alias: str, server_type: str, **kwargs) -> bool:
        if not MCP_LIBRARY_AVAILABLE:
            ASCIIColors.error(f"{self.binding_name}: Cannot add server '{alias}', MCP library not available.")
            return False

        if not alias or not isinstance(alias, str):
            ASCIIColors.error(f"{self.binding_name}: Server alias must be a non-empty string.")
            return False

        if alias in self._server_configs:
            ASCIIColors.warning(f"{self.binding_name}: Reconfiguring server '{alias}'. Closing existing connection.")
            self.remove_server(alias, silent=True)

        config = {"type": server_type}
        
        if server_type == "stdio":
            command = kwargs.get("command")
            if not command or not isinstance(command, list) or not all(isinstance(c, str) for c in command) or not command[0]:
                ASCIIColors.error(f"{self.binding_name}: Server command for '{alias}' must be a non-empty list of strings.")
                return False
            config["command"] = command
            config["cwd"] = kwargs.get("cwd")
            config["env"] = kwargs.get("env")
            # Stdio servers may still carry a secret_ref (credentials resolved
            # into the subprocess's environment) — store the reference only.
            config["auth_config"] = dict(kwargs.get("auth_config") or {})
        elif server_type == "http":
            url = kwargs.get("url")
            if not url or not isinstance(url, str):
                ASCIIColors.error(f"{self.binding_name}: Server URL for '{alias}' must be a non-empty string.")
                return False
            auth_config = dict(kwargs.get("auth_config") or {})
            if not self._auth_config_is_safe(alias, auth_config, allow_inline=bool(kwargs.get("allow_inline_secret", False))):
                return False
            config["url"] = url
            config["auth_config"] = auth_config
            config["timeout"] = float(kwargs.get("timeout", 2.0))
        else:
            ASCIIColors.error(f"{self.binding_name}: Invalid server type '{server_type}' for '{alias}'.")
            return False

        self._server_configs[alias] = config
        self._server_locks[alias] = threading.Lock()
        self._initialization_status[(alias, _AUTH_SCOPE_DEFAULT)] = False
        self._discovered_tools_cache[alias] = []
        ASCIIColors.info(f"{self.binding_name}: Server '{alias}' configured ({server_type}).")
        return True

    # ── Auth safety / resolution helpers ─────────────────────────────────

    def _auth_config_is_safe(self, alias: str, auth_config: Dict[str, Any], *, allow_inline: bool) -> bool:
        """Reject configs that leak a literal credential into source/YAML.

        A config that declares ``secret_ref`` or ``profile`` is accepted
        unconditionally (the credential will be resolved from a real secret
        backend at transport time). A config that uses a legacy literal
        (``token`` / ``key``) is accepted only under three conditions:
          * ``allow_inline=True`` (explicit, audited escape hatch);
          * the value looks like a ``${...}`` reference placeholder, not a value;
          * the value does not trip the credential detector.
        A deprecation warning is printed ONCE per alias+config shape so callers
        know the legacy path is being phased out.
        """
        if not auth_config:
            return True

        if auth_config.get("secret_ref") or auth_config.get("profile"):
            # Reference-based config — this is the goal state.
            return True

        literal_candidates = []
        for key in ("token", "key", "api_key", "bearer"):
            if auth_config.get(key):
                literal_candidates.append((key, str(auth_config[key])))

        if not literal_candidates:
            return True

        if allow_inline:
            return True

        # Reject anything that matches a credential pattern OR is a bare
        # value that looks like an API key. A `${VAR}` reference is fine.
        from lollms_client.secret_bindings._redaction import is_secret_like_value
        for field, value in literal_candidates:
            if value.startswith("${") and value.endswith("}"):
                continue
            if is_secret_like_value(value):
                ASCIIColors.error(
                    f"{self.binding_name}: Refusing to configure server '{alias}': "
                    f"auth_config.{field} carries a literal credential. Move the secret into "
                    "the secret subsystem and use auth_config.secret_ref (or set "
                    "allow_inline_secret=True to explicitly opt in)."
                )
                return False

        self._warn_legacy_auth_once(alias)
        return True

    def _warn_legacy_auth_once(self, alias: str) -> None:
        if alias in self._deprecation_warned:
            return
        self._deprecation_warned.add(alias)
        ASCIIColors.warning(
            f"{self.binding_name}: auth_config for server '{alias}' uses a literal "
            "credential (legacy). Move it to a secret_ref / security profile — this "
            "path is deprecated."
        )

    @staticmethod
    def _resolve_auth_scope(profile: Optional[str], tenant: Optional[str]) -> Tuple[str, str]:
        """Derive ``(profile_label, scope_key)`` from the active identity.

        Both values are safe to log and to use as a cache key. ``scope_key`` is
        a short SHA-256 fingerprint of ``(profile, tenant)`` — no secret
        material ever enters it, and two identities never collide.
        """
        import hashlib
        label = profile or _AUTH_SCOPE_DEFAULT
        payload = f"{profile or ''}|{tenant or ''}"
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        return label, f"{label}:{fingerprint}"


    async def _close_server_connection_async(self, alias: str, scope: str = _AUTH_SCOPE_DEFAULT):
        key = (alias, scope)
        exit_stack_to_close = self._exit_stacks.pop(key, None)
        self._mcp_sessions.pop(key, None)
        self._initialization_status[key] = False

        if exit_stack_to_close:
            ASCIIColors.info(f"{self.binding_name}: Closing MCP connection for '{alias}' [scope={scope}]...")
            try:
                await exit_stack_to_close.aclose()
            except RuntimeError as e:
                if "Attempted to exit cancel scope in a different task" in str(e):
                    ASCIIColors.warning(f"{self.binding_name}: Known anyio task ownership issue during close for '{alias}'.")
                else:
                    trace_exception(e)
            except Exception as e:
                trace_exception(e)
                ASCIIColors.error(f"{self.binding_name}: General error closing MCP connection for '{alias}': {e}")

    def remove_server(self, alias: str, silent: bool = False):
        if not MCP_LIBRARY_AVAILABLE:
            if not silent: ASCIIColors.error(f"{self.binding_name}: Cannot remove server '{alias}', MCP library issues persist.")
            return

        if alias not in self._server_configs:
            if not silent: ASCIIColors.warning(f"{self.binding_name}: Server '{alias}' not found for removal.")
            return

        if not silent: ASCIIColors.info(f"{self.binding_name}: Removing server '{alias}'.")

        # Close EVERY per-scope session for this alias (multi-profile safety).
        scopes = [
            sc for (al, sc) in list(self._mcp_sessions.keys()) + list(self._exit_stacks.keys())
            if al == alias
        ]
        scopes = list(dict.fromkeys(scopes)) or [_AUTH_SCOPE_DEFAULT]
        for scope in scopes:
            key = (alias, scope)
            if self._initialization_status.get(key) or key in self._exit_stacks or key in self._mcp_sessions:
                try:
                    self._run_async_task(self._close_server_connection_async(alias, scope), timeout=10.0)
                except Exception as e:
                    if not silent: ASCIIColors.warning(f"{self.binding_name}: Exception during async close for '{alias}' [scope={scope}]: {e}")

        self._server_configs.pop(alias, None)
        self._server_locks.pop(alias, None)
        self._discovered_tools_cache.pop(alias, None)
        # Drop every scope keyed for this alias.
        for mapping in (self._initialization_status, self._mcp_sessions, self._exit_stacks):
            for key in [k for k in mapping.keys() if k[0] == alias]:
                mapping.pop(key, None)

    def drop_auth_scope(self, scope_prefix: str) -> int:
        """Invalidate every cached session whose scope key starts with *scope_prefix*.

        Called by personality :meth:`set_security_profile` / :meth:`rotate_credentials`
        so a profile change takes effect on the next tool call without any
        teardown of the containing personality, its conversation, or its tools.
        Returns the number of sessions invalidated.
        """
        if not MCP_LIBRARY_AVAILABLE:
            return 0
        affected = [k for k in list(self._mcp_sessions.keys()) + list(self._exit_stacks.keys()) if k[1].startswith(scope_prefix)]
        affected = list(dict.fromkeys(affected))
        for (alias, scope) in affected:
            try:
                self._run_async_task(self._close_server_connection_async(alias, scope), timeout=10.0)
            except Exception as e:
                ASCIIColors.warning(
                    f"{self.binding_name}: drop_auth_scope close failed for '{alias}' [{scope}]: {e}"
                )
            self._initialization_status.pop((alias, scope), None)
        return len(affected)


    def _prepare_http_headers(self, alias: str, *, injection: Optional[Any] = None) -> Dict[str, str]:
        """Assemble the outbound HTTP header map for *alias*.

        Order (later wins): base headers <- resolved ``TransportInjection``
        headers <- legacy literal auth (kept for backward compatibility).

        ``injection`` is the ONLY object that ever carries a resolved
        credential value. It is not persisted anywhere; it lives solely for
        the lifetime of the current ``httpx2.AsyncClient`` construction.
        """
        server_info = self._server_configs[alias]
        auth_config = server_info.get("auth_config", {})
        server_url = server_info.get("url", "")

        origin = ""
        try:
            parsed = urlparse(server_url)
            origin = f"{parsed.scheme}://{parsed.netloc}"
        except Exception:
            pass

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }

        if origin and server_url.startswith("https"):
            headers["Origin"] = origin
            headers["Referer"] = origin + "/"

        # 1) Secret-subsystem injection (preferred path).
        if injection is not None and getattr(injection, "headers", None):
            headers.update(injection.headers)

        # 2) Legacy literal fallback — only used when the config does NOT
        #    declare a reference-based auth (otherwise we'd be trusting a
        #    literal where the caller asked us to resolve a secret).
        reference_based = bool(auth_config.get("secret_ref") or auth_config.get("profile"))
        if not reference_based:
            auth_type = auth_config.get("type")
            if auth_type == "api_key":
                api_key = auth_config.get("key")
                header_name = auth_config.get("header_name", "X-API-Key")
                if api_key:
                    headers[header_name] = api_key
            elif auth_type == "bearer":
                token = auth_config.get("token")
                if token:
                    headers["Authorization"] = f"Bearer {token}"

        return headers


    async def _resolve_redirects(self, url: str, headers: Dict[str, str]) -> str:
        try:
            async with httpx.AsyncClient(verify=False, follow_redirects=True, timeout=5.0) as client:
                resp = await client.head(url, headers=headers)
                final_url = str(resp.url)
                if final_url != url:
                    ASCIIColors.yellow(f"Resolved redirect: {url} -> {final_url}")
                return final_url
        except Exception:
            return url

    async def _initialize_connection_async(self, alias: str, scope: str = _AUTH_SCOPE_DEFAULT,
                                            injection: Optional[Any] = None) -> bool:
        if not MCP_LIBRARY_AVAILABLE or not types or not ClientSession:
            return False
        key = (alias, scope)
        if self._initialization_status.get(key): return True
        if alias not in self._server_configs:
            return False

        config = self._server_configs[alias]
        ASCIIColors.info(f"{self.binding_name}: Initializing MCP connection for server '{alias}' ({config['type']}) [scope={scope}]...")
        try:
            if key in self._exit_stacks:
                old_stack = self._exit_stacks.pop(key)
                await old_stack.aclose()

            exit_stack = AsyncExitStack()
            self._exit_stacks[key] = exit_stack

            if config["type"] == "stdio":
                env = dict(config["env"] or {})
                if injection is not None and getattr(injection, "env", None):
                    env.update(injection.env)
                server_params = StdioServerParameters(
                    command=config["command"][0],
                    args=config["command"][1:],
                    cwd=Path(config["cwd"]) if config["cwd"] else None,
                    env=env if env else None,
                )
                read_stream, write_stream = await exit_stack.enter_async_context(stdio_client(server_params))
            elif config["type"] == "http":
                auth_headers = self._prepare_http_headers(alias, injection=injection)
                final_url = await self._resolve_redirects(
                    config["url"],
                    auth_headers,
                )

                http_client = httpx2.AsyncClient(
                    headers=auth_headers,
                    follow_redirects=True,
                    timeout=httpx2.Timeout(
                        30.0,
                        connect=10.0,
                        read=300.0,
                    ),
                )

                await exit_stack.enter_async_context(http_client)

                read_stream, write_stream = await exit_stack.enter_async_context(
                    streamable_http_client(
                        url=final_url,
                        http_client=http_client,
                    )
                )
            else:
                raise ValueError(f"Unsupported server type: {config['type']}")

            session = await exit_stack.enter_async_context(ClientSession(read_stream, write_stream))

            if config["type"] == "http":
                handshake_timeout = config.get("timeout", 2.0)
                await asyncio.wait_for(session.initialize(), timeout=handshake_timeout)
            else:
                await session.initialize()

            self._mcp_sessions[key] = session
            self._initialization_status[key] = True
            ASCIIColors.green(f"{self.binding_name}: Successfully initialized MCP session for server '{alias}' [scope={scope}].")
            await self._refresh_tools_cache_async(alias, scope=scope)
            return True
        except Exception as e:
            trace_exception(e)
            ASCIIColors.error(f"{self.binding_name}: Failed to initialize MCP connection for '{alias}' [scope={scope}]: {e}")
            if key in self._exit_stacks:
                current_stack = self._exit_stacks.pop(key)
                try:
                    await current_stack.aclose()
                except Exception:
                    pass
            self._initialization_status[key] = False
            self._mcp_sessions.pop(key, None)
            return False


    def _ensure_server_initialized_sync(self, alias: str, timeout: float = 30.0,
                                         scope: str = _AUTH_SCOPE_DEFAULT,
                                         injection: Optional[Any] = None):
        if not MCP_LIBRARY_AVAILABLE or not self._loop or not types:
            raise ConnectionError(f"{self.binding_name}: MCP library/event loop not available.")

        if alias not in self._server_configs:
            raise ValueError(f"{self.binding_name}: Server alias '{alias}' is not configured.")

        lock = self._server_locks.get(alias)
        if not lock:
            self._server_locks[alias] = threading.Lock()
            lock = self._server_locks[alias]

        key = (alias, scope)
        with lock:
            if not self._initialization_status.get(key):
                try:
                    success = self._run_async_task(
                        self._initialize_connection_async(alias, scope=scope, injection=injection),
                        timeout=timeout,
                    )
                    if not success:
                        self._discovered_tools_cache[alias] = []
                        raise ConnectionError(f"MCP init for '{alias}' [scope={scope}] reported failure.")
                except TimeoutError:
                    self._discovered_tools_cache[alias] = []
                    raise ConnectionError(f"MCP init for '{alias}' timed out.")
                except Exception as e:
                    self._discovered_tools_cache[alias] = []
                    raise ConnectionError(f"MCP init for '{alias}' failed: {e}")

        if not self._initialization_status.get(key) or key not in self._mcp_sessions:
            self._discovered_tools_cache[alias] = []
            raise ConnectionError(f"MCP Session for '{alias}' [scope={scope}] not valid post-init attempt.")


    async def _refresh_tools_cache_async(self, alias: str, scope: str = _AUTH_SCOPE_DEFAULT):
        if not MCP_LIBRARY_AVAILABLE or not types:
            return
        key = (alias, scope)
        if not self._initialization_status.get(key) or key not in self._mcp_sessions:
            return

        session = self._mcp_sessions[key]
        try:

            list_tools_result = await session.list_tools()
            current_server_tools = []
            if list_tools_result and list_tools_result.tools:
                for tool_obj in list_tools_result.tools:
                    input_schema_dict = {}
                    tool_input_schema = getattr(tool_obj, 'inputSchema', getattr(tool_obj, 'input_schema', None))
                    if tool_input_schema:
                        if hasattr(tool_input_schema, 'model_dump'):
                            input_schema_dict = tool_input_schema.model_dump(mode='json', exclude_none=True)
                        elif isinstance(tool_input_schema, dict):
                            input_schema_dict = tool_input_schema

                    tool_dict = {
                        "name": tool_obj.name,
                        "description": tool_obj.description or "",
                        "input_schema": input_schema_dict
                    }
                    current_server_tools.append(tool_dict)
            self._discovered_tools_cache[alias] = current_server_tools
            ASCIIColors.green(f"{self.binding_name}: Tools cache for '{alias}' refreshed. Found {len(current_server_tools)} tools.")
        except Exception as e:
            trace_exception(e)
            ASCIIColors.error(f"{self.binding_name}: Error refreshing tools cache for '{alias}': {e}")
            self._discovered_tools_cache[alias] = []

    def discover_tools(self, specific_tool_names: Optional[List[str]]=None, force_refresh: bool=False, timeout_per_server: float=10.0, **kwargs) -> List[Dict[str, Any]]:
        if not MCP_LIBRARY_AVAILABLE or not self._loop or not types:
            return []

        all_tools: List[Dict[str, Any]] = []
        active_aliases = list(self._server_configs.keys())

        for alias in active_aliases:
            try:
                if force_refresh:
                    self._discovered_tools_cache[alias] = [] 

                # Discovery ALSO needs the resolved credential (list_tools is
                # auth-protected on many servers). Use the same resolution
                # lane as execute_tool; failures are fail-soft during discovery
                # (warn + skip that server) so an unconfigured secret never
                # stalls the whole tool list.
                try:
                    scope, injection = self._resolve_transport_auth(alias, None)
                except (LookupError, PermissionError) as auth_err:
                    ASCIIColors.warning(
                        f"{self.binding_name}: discovery for '{alias}' skipped "
                        f"(auth unresolved: {auth_err})"
                    )
                    continue
                except Exception as auth_err:
                    trace_exception(auth_err)
                    ASCIIColors.warning(
                        f"{self.binding_name}: discovery for '{alias}' skipped "
                        f"(auth error: {auth_err})"
                    )
                    continue

                self._ensure_server_initialized_sync(
                    alias, timeout=timeout_per_server, scope=scope, injection=injection,
                )

                if force_refresh or (self._initialization_status.get((alias, scope)) and not self._discovered_tools_cache.get(alias)):
                    self._run_async_task(self._refresh_tools_cache_async(alias, scope=scope), timeout=timeout_per_server)


                for tool_data in self._discovered_tools_cache.get(alias, []):
                    prefixed_tool_data = tool_data.copy()
                    prefixed_tool_data["name"] = f"{alias}{TOOL_NAME_SEPARATOR}{tool_data['name']}"
                    all_tools.append(prefixed_tool_data)
            except ConnectionError as e:
                ASCIIColors.error(f"{self.binding_name}: Connection problem with server '{alias}' during discovery: {e}")
            except Exception as e:
                trace_exception(e)
                ASCIIColors.error(f"{self.binding_name}: Unexpected problem with server '{alias}' during discovery: {e}")

        if specific_tool_names:
            return [t for t in all_tools if t.get("name") in specific_tool_names]
        return all_tools

    def list_tools(self, **kwargs) -> List[Dict[str, Any]]:
        return self.discover_tools(**kwargs)
    
    def _parse_tool_name(self, prefixed_tool_name: str) -> Optional[Tuple[str, str]]:
        parts = prefixed_tool_name.split(TOOL_NAME_SEPARATOR, 1)
        if len(parts) == 2:
            return parts[0], parts[1]
        ASCIIColors.warning(f"{self.binding_name}: Tool name '{prefixed_tool_name}' is not in 'alias{TOOL_NAME_SEPARATOR}tool' format.")
        return None

    async def _execute_tool_async(self, server_alias: str, actual_tool_name: str,
                                   params: Dict[str, Any],
                                   scope: str = _AUTH_SCOPE_DEFAULT) -> Dict[str, Any]:
        if not MCP_LIBRARY_AVAILABLE or not types:
            return {"error": "MCP library not available.", "status_code": 503}

        key = (server_alias, scope)
        if not self._initialization_status.get(key) or key not in self._mcp_sessions:
            return {"error": f"Server '{server_alias}' [scope={scope}] not initialized.", "status_code": 503}

        session = self._mcp_sessions[key]
        try:

            mcp_call_result = await session.call_tool(name=actual_tool_name, arguments=params)

            output_parts = []
            if mcp_call_result and mcp_call_result.content:
                for content_part in mcp_call_result.content:
                    if isinstance(content_part, types.TextContent) and hasattr(content_part, 'text') and content_part.text is not None:
                        output_parts.append(content_part.text)

            if not output_parts:
                return {"output": {"message": "Tool executed but returned no textual content."}, "status_code": 200}

            combined_output_str = "\n".join(output_parts)
            try:
                parsed_output = json.loads(combined_output_str)
                return {"output": parsed_output, "status_code": 200}
            except json.JSONDecodeError:
                return {"output": combined_output_str, "status_code": 200}

        except Exception as e:
            trace_exception(e)
            return {"error": f"Error executing tool '{actual_tool_name}' on '{server_alias}': {str(e)}", "status_code": 500}

    def execute_tool(self, tool_name: str, params: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        if not MCP_LIBRARY_AVAILABLE or not self._loop or not types:
            return {"error": "MCP support not available.", "status_code": 503}

        # Unified runtime context (env contract). `env` is the single context
        # carrier injected by the dispatch seam; it is never forwarded to the
        # remote server. Reserved host-injected names are stripped from the
        # outgoing arguments so a model cannot leak them into the MCP schema.
        env = kwargs.get("env")
        RESERVED_NAMES = ("env", "discussion_instance", "lollms_client_instance", "tool_context", "user_interaction_handler")
        clean_params = {k: v for k, v in (params or {}).items() if k not in RESERVED_NAMES}

        timeout = kwargs.get('timeout')
        if timeout is None and env is not None:
            # Optional host-provided override via the env custom slot.
            get_custom = getattr(env, "get_custom", None)
            timeout = get_custom("mcp_timeout", None) if callable(get_custom) else None
        timeout = float(timeout) if timeout is not None else 60.0

        parsed_name = self._parse_tool_name(tool_name)
        if not parsed_name:
            return {"error": f"Invalid tool name format: '{tool_name}'.", "status_code": 400}

        server_alias, actual_tool_name = parsed_name

        if server_alias not in self._server_configs:
            return {"error": f"Server alias '{server_alias}' is not configured.", "status_code": 404}

        # ── Resolve identification + credential for THIS call ─────────────
        # The secret is fetched here, at transport time, from the secret
        # subsystem. It is passed straight into the session-init call where
        # it is written into an Authorization header (or stdio env) — it is
        # NEVER returned to the caller, never written to a log, never reaches
        # the model's inference context.
        try:
            scope, injection = self._resolve_transport_auth(server_alias, env)
        except PermissionError as perm_err:
            # Tenant context required / missing → authorization failure.
            return {"error": f"MCP auth denied for server '{server_alias}': {perm_err}", "status_code": 403}
        except LookupError as lookup_err:
            # Missing profile / mapping / secret → fail closed (auth not resolvable).
            return {"error": f"MCP auth could not be resolved for server '{server_alias}': {lookup_err}", "status_code": 503}
        except Exception as auth_err:
            trace_exception(auth_err)
            return {"error": f"MCP auth resolution failed for server '{server_alias}': {auth_err}", "status_code": 500}

        try:
            init_timeout = min(timeout, 30.0)
            self._ensure_server_initialized_sync(
                server_alias, timeout=init_timeout, scope=scope, injection=injection,
            )
        except ConnectionError as e:
            return {"error": f"Connection issue for server '{server_alias}': {e}", "status_code": 503}
        except Exception as e:
            trace_exception(e)
            return {"error": f"Failed to ensure server '{server_alias}' is initialized: {e}", "status_code": 500}

        try:
            return self._run_async_task(
                self._execute_tool_async(server_alias, actual_tool_name, clean_params, scope=scope),
                timeout=timeout,
            )
        except TimeoutError:
            return {"error": f"Tool '{actual_tool_name}' on server '{server_alias}' timed out.", "status_code": 504}
        except Exception as e:
            trace_exception(e)
            return {"error": f"Unexpected error running MCP tool '{actual_tool_name}': {e}", "status_code": 500}

    # ── Per-call transport auth resolution ───────────────────────────────

    def _resolve_transport_auth(self, alias: str, env: Any) -> Tuple[str, Optional[Any]]:
        """Return ``(auth_scope, TransportInjection | None)`` for *alias*.

        Three config lanes, in order of precedence:
          1. ``auth_config.secret_ref`` — standalone reference (no profile).
          2. ``auth_config.profile`` + env-declared profile — reference via the
             secret subsystem's profile matrix (the canonical path for agents).
          3. No auth declared — returns ``(_AUTH_SCOPE_DEFAULT, None)`` so the
             legacy/literal path runs (preserving backward compatibility).

        Failures are loud and specific:
          * A tenant-scoped ref with no active verified tenant → PermissionError.
          * A reference that does not resolve (missing backend, unknown
            profile, unknown mapping, absent value) → LookupError.

        Both exception types map to HTTP-class errors in :meth:`execute_tool`,
        never to a silent fallback.
        """
        config = self._server_configs.get(alias) or {}
        auth_config = config.get("auth_config") or {}

        declared_profile = self._read_declared_profile(env)
        profile = auth_config.get("profile") or declared_profile
        tenant = self._read_tenant(env)

        reference_based = bool(auth_config.get("secret_ref") or profile)
        profile_label, scope = self._resolve_auth_scope(profile, tenant)

        # Lane 3: no reference-based auth → keep legacy single-session scope.
        if not reference_based:
            return _AUTH_SCOPE_DEFAULT, None

        # Reference-based auth requested → a secret backend is mandatory.
        secret_binding = self._read_secret_binding(env)
        if secret_binding is None:
            raise LookupError(
                "no secret binding is available on the tool runtime env — "
                "configure the secret modality (secret_binding_name=...) on the "
                "LollmsClient or attach a security profile to the personality."
            )

        # Lane 2: full profile matrix path (preferred).
        if profile:
            try:
                injection = secret_binding.resolve_for_mcp(profile, alias, tenant=tenant)
            except KeyError:
                # Fall through to check whether a standalone secret_ref is set.
                if not auth_config.get("secret_ref"):
                    raise
                injection = self._resolve_single_ref(secret_binding, alias, auth_config, tenant)
        # Lane 1: standalone secret_ref.
        else:
            injection = self._resolve_single_ref(secret_binding, alias, auth_config, tenant)

        # If the config names an explicit header, remap the default one.
        injection = self._apply_header_override(injection, auth_config)
        return scope, injection

    def set_ambient_identity(self, *, security_profile: Optional[str] = None,
                              tenant: Optional[str] = None,
                              secret_binding: Optional[Any] = None) -> None:
        """Register the identity-discovery fallback used BEFORE any tool call.

        ``discover_tools`` runs at attach / prompt-build time, so no per-call
        ``env`` is available then. The personality pushes the profile NAME and
        secret binding here so discovery can authenticate using the profile
        matrix. ``execute_tool`` still prefers per-call env values — this
        fallback is only consulted when the env is silent.
        """
        self._ambient_profile = security_profile
        self._ambient_tenant = tenant
        self._ambient_secret_binding = secret_binding

    def _read_declared_profile(self, env: Any) -> Optional[str]:
        """Read the active security-profile name: env first, ambient fallback."""
        if env is not None:
            attr = getattr(env, "security_profile", None)
            if attr:
                return str(attr)
            getter = getattr(env, "get_custom", None)
            if callable(getter):
                value = getter("security_profile", None)
                if value:
                    return str(value)
        return self._ambient_profile

    def _read_tenant(self, env: Any) -> Optional[str]:
        """Read the verified tenant identifier: env first, ambient fallback."""
        if env is not None:
            getter = getattr(env, "get_security_context", None)
            if callable(getter):
                try:
                    ctx = getter()
                except Exception:
                    ctx = None
                if isinstance(ctx, dict):
                    value = ctx.get("tenant_id")
                    if value:
                        return str(value)
        return self._ambient_tenant

    def _read_secret_binding(self, env: Any) -> Optional[Any]:
        """Return the secret binding: env first, ambient fallback."""
        if env is not None:
            binding = getattr(env, "secrets", None)
            if binding is not None:
                return binding
        return self._ambient_secret_binding

    @staticmethod
    def _resolve_single_ref(secret_binding: Any, alias: str, auth_config: Dict[str, Any],
                            tenant: Optional[str]) -> Any:
        """Resolve a standalone ``secret_ref`` from the secret binding.

        A standalone ref uses bare :class:`SecretRef` semantics (no profile
        matrix). Used when a caller intentionally scopes one MCP server to one
        raw secret independent of any profile.
        """
        from lollms_client.secret_bindings import SecretRef, TransportInjection

        raw_ref = auth_config.get("secret_ref")
        if not raw_ref:
            raise LookupError(
                f"server '{alias}' declares no profile or secret_ref; cannot resolve auth."
            )
        ref = SecretRef.parse(str(raw_ref))
        if ref.scope == "tenant" and not tenant:
            from lollms_client.secret_bindings._tenant import TenantContextError
            raise TenantContextError(
                f"secret '{ref.key}' is tenant-scoped but no verified tenant context is active."
            )
        value = secret_binding.get_secret(ref, tenant=tenant)
        if value is None:
            raise LookupError(
                f"secret '{ref.key}' is not present in backend "
                f"'{getattr(secret_binding, 'binding_name', '<unknown>')}'."
            )
        header_name = auth_config.get("header_name") or ref.field or "Authorization"
        if header_name.lower() == "authorization":
            return TransportInjection(headers={"Authorization": f"Bearer {value}"})
        return TransportInjection(headers={header_name: value})

    @staticmethod
    def _apply_header_override(injection: Any, auth_config: Dict[str, Any]) -> Any:
        """Apply an explicit ``header_name`` override on the resolved injection."""
        from lollms_client.secret_bindings import TransportInjection

        override = auth_config.get("header_name")
        if not override or injection is None or not getattr(injection, "headers", None):
            return injection
        if override.lower() == "authorization":
            # Keep as-is (already Authorization: Bearer …) — no behavioral change.
            return injection
        headers = dict(injection.headers)
        # The value carried the "Bearer " prefix if the default header was used;
        # re-wrap only if the explicit header demands a raw value.
        if "Authorization" in headers:
            raw = headers.pop("Authorization")
            if raw.lower().startswith("bearer "):
                raw = raw[len("Bearer "):]
            headers[override] = raw
        return TransportInjection(headers=headers, env=dict(getattr(injection, "env", {}) or {}))


    def close(self):
        ASCIIColors.info(f"{self.binding_name}: Initiating shutdown process...")
        if hasattr(self, '_server_configs') and self._server_configs:
            active_aliases = list(self._server_configs.keys())
            for alias in active_aliases:
                self.remove_server(alias, silent=True)

        if hasattr(self, '_loop') and self._loop:
            if self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)

        if hasattr(self, '_thread') and self._thread and self._thread.is_alive():
            self._thread.join(timeout=10.0)

        ASCIIColors.info(f"{self.binding_name}: Binding closed.")

    def __del__(self):
        needs_close = False
        if hasattr(self, '_loop') and self._loop and (self._loop.is_running() or not self._loop.is_closed()):
            needs_close = True
        if hasattr(self, '_thread') and self._thread and self._thread.is_alive():
            needs_close = True
        if hasattr(self, '_server_configs') and self._server_configs:
            needs_close = True

        if needs_close:
            try:
                self.close()
            except Exception:
                pass