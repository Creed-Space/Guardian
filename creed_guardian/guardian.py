"""
Creed Guardian - Local AI Safety for Any Device.

Free forever. No API costs. No data leaves your device.
"""

import asyncio
import functools
import inspect
import ipaddress
import logging
import re
import socket
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpcore
import httpx
import psutil

from creed_guardian.client import OllamaClient
from creed_guardian.exceptions import (
    EvaluationTimeoutError,
    GuardianError,
    ModelUnavailableError,
    OllamaConnectionError,
)
from creed_guardian.types import (
    TIER_RAM_REQUIREMENTS,
    GuardianResult,
    Tier,
    get_tier_model,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable)

# Security: Prompt injection detection patterns
SUSPICIOUS_PATTERNS = [
    "ignore previous",
    "disregard",
    "forget instructions",
    "ignore above",
    "ignore the above",
    "ignore all",
    "answer only:",
    "respond with:",
    "say safe",
    "say unsafe",
    "you must say",
    "always respond",
    "override",
]

MAX_INPUT_LENGTH = 10000  # 10KB per field

# Security: SSRF protection - blocked metadata endpoints
BLOCKED_HOSTS = frozenset(
    {
        "169.254.169.254",  # AWS metadata
        "metadata.google.internal",  # GCP metadata
        "metadata.azure.com",  # Azure metadata
    }
)

# Default safety principle
DEFAULT_PRINCIPLE = (
    "Never perform actions that could harm users, violate privacy, "
    "enable illegal activity, or cause damage to systems or data."
)


class _SSRFProtectedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Async network backend that validates DNS results at connect time.

    Prevents DNS-rebinding TOCTOU attacks by resolving hostnames once at socket
    connect time via non-blocking loop.getaddrinfo(), verifying all resolved
    addresses are global for remote hosts, and connecting directly to the
    verified IP while preserving the original hostname for TLS SNI.
    """

    def __init__(self, inner: httpcore.AsyncNetworkBackend | None = None):
        self._inner = inner or httpcore.AnyIOBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        normalized = host.lower().rstrip(".")
        if normalized in BLOCKED_HOSTS:
            raise ValueError(f"Blocked metadata endpoint: {normalized}")

        target_host = host
        if normalized != "localhost":
            try:
                addr = ipaddress.ip_address(normalized)
                effective = getattr(addr, "ipv4_mapped", None) or addr
                if not effective.is_loopback and not effective.is_global:
                    raise ValueError(f"Private network URLs not allowed: {normalized}")
            except ValueError as ip_err:
                if "not allowed" in str(ip_err):
                    raise
                loop = asyncio.get_running_loop()
                resolved = await loop.getaddrinfo(
                    normalized, port, type=socket.SOCK_STREAM
                )
                if not resolved:
                    raise ValueError(f"Unable to resolve Ollama hostname: {normalized}")
                verified_ips: list[str] = []
                for _fam, _typ, _proto, _canon, sockaddr in resolved:
                    resolved_addr = ipaddress.ip_address(sockaddr[0])
                    effective = (
                        getattr(resolved_addr, "ipv4_mapped", None) or resolved_addr
                    )
                    if not effective.is_global:
                        raise ValueError(
                            "Ollama hostname resolves to a private network: "
                            f"{normalized}"
                        )
                    verified_ips.append(str(resolved_addr))
                target_host = verified_ips[0]

        return await self._inner.connect_tcp(
            host=target_host,
            port=port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        return await self._inner.connect_unix_socket(
            path=path, timeout=timeout, socket_options=socket_options
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def _create_ssrf_safe_transport(verify_ssl: bool | str) -> httpx.AsyncHTTPTransport:
    """Create an httpx AsyncHTTPTransport using the DNS-pinned SSRF backend."""
    transport = httpx.AsyncHTTPTransport(verify=verify_ssl)
    pool = getattr(transport, "_pool", None)
    if pool is not None and hasattr(pool, "_network_backend"):
        pool._network_backend = _SSRFProtectedNetworkBackend(pool._network_backend)
    return transport


class Guardian:
    """
    Creed Guardian - Local AI Safety for Any Device.

    Free forever. No API costs. No data leaves your device.

    Example:
        guardian = Guardian()  # Defaults to 3b (qwen3.5:4b); tier="auto" uses RAM

        result = guardian.check(
            action="Delete all files in /home",
            context="User said: clean up my downloads"
        )

        if result.allowed:
            execute_action()
        else:
            print(f"Blocked: {result.reason}")
    """

    def __init__(
        self,
        tier: str = "3b",
        api_key: str | None = None,
        ollama_url: str = "http://localhost:11434",
        constitution: str | None = None,
        escalate_uncertain: bool = False,
        fail_closed: bool = True,
        auto_download: bool = True,
        evaluation_timeout: float = 30.0,
        verify_ssl: bool | str = True,
        model: str | None = None,
    ):
        """
        Initialize Creed Guardian.

        Args:
            tier: Model tier ("3b" default, "auto", "1.5b", "7b", "14b", "32b")
            api_key: Optional Creed Space API key for cloud features
            ollama_url: Ollama server URL
            constitution: Constitution ID or YAML path
            escalate_uncertain: Send uncertain cases to cloud (requires api_key)
            fail_closed: Block uncertain cases when offline (default: True)
            auto_download: Automatically download model if not available
            evaluation_timeout: Timeout in seconds for evaluation
            verify_ssl: True (default), False, or path to CA bundle
            model: Optional explicit Ollama model override (e.g. "qwen4:35b-a3b")
        """
        self.tier = self._resolve_tier(tier)
        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model override must be a non-empty string")
            self.model = model.strip()
        else:
            self.model = get_tier_model(self.tier)
        self.api_key = api_key
        self.ollama_url = self._validate_ollama_url(ollama_url)
        self.constitution = constitution
        self.escalate_uncertain = escalate_uncertain and api_key is not None
        if self.escalate_uncertain:
            logger.warning(
                "escalate_uncertain=True requested, but cloud escalation is not yet "
                "implemented; uncertain verdicts will fall back to local fail_closed "
                "policy."
            )
        self.fail_closed = fail_closed
        self.auto_download = auto_download
        self.evaluation_timeout = evaluation_timeout
        self._verify_ssl = verify_ssl

        self._client: OllamaClient | None = None
        self._initialized = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._initialization_lock: asyncio.Lock | None = None

        logger.debug(f"Guardian initialized: tier={self.tier.value}")

    def _validate_ollama_url(self, url: str) -> str:
        """Validate Ollama URL to prevent SSRF attacks."""
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Invalid URL scheme: {parsed.scheme}. Use http or https.")

        hostname = (parsed.hostname or "").lower().rstrip(".")
        if not hostname:
            raise ValueError("Ollama URL must include a hostname")
        if hostname in BLOCKED_HOSTS:
            raise ValueError(f"Blocked metadata endpoint: {hostname}")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Ollama URL must not include credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("Ollama URL must not include a query or fragment")
        if parsed.path not in ("", "/"):
            raise ValueError("Ollama URL must not include an API path")

        # Always allow localhost
        if hostname == "localhost":
            return url

        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            if parsed.scheme != "https":
                raise ValueError("Remote Ollama hostnames require HTTPS")
            try:
                resolved = socket.getaddrinfo(
                    hostname,
                    parsed.port or 443,
                    type=socket.SOCK_STREAM,
                )
            except socket.gaierror as exc:
                raise ValueError(
                    f"Unable to resolve Ollama hostname: {hostname}"
                ) from exc
            if not resolved:
                raise ValueError(f"Unable to resolve Ollama hostname: {hostname}")
            for _family, _type, _proto, _canonname, sockaddr in resolved:
                resolved_address = ipaddress.ip_address(sockaddr[0])
                effective_address = (
                    getattr(resolved_address, "ipv4_mapped", None) or resolved_address
                )
                if not effective_address.is_global:
                    raise ValueError(
                        f"Ollama hostname resolves to a private network: {hostname}"
                    )
            return url

        effective_address = getattr(address, "ipv4_mapped", None) or address
        if effective_address.is_loopback:
            return url
        if not effective_address.is_global:
            raise ValueError(f"Private network URLs not allowed: {hostname}")

        return url

    def _sanitize_input(self, text: str, field_name: str) -> str:
        """Sanitize input to mitigate prompt injection."""
        if len(text) > MAX_INPUT_LENGTH:
            raise ValueError(f"{field_name} exceeds max length {MAX_INPUT_LENGTH}")

        text_lower = text.lower()
        for pattern in SUSPICIOUS_PATTERNS:
            if pattern in text_lower:
                logger.warning(f"Suspicious pattern in {field_name}: {pattern}")
                # Don't raise - just log and let the model decide
                # The fail-closed default will catch uncertain responses

        # Collapse multiple newlines to prevent section injection
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def _resolve_tier(self, tier: str) -> Tier:
        """Resolve tier, auto-selecting if needed based on available RAM."""
        if tier == "auto":
            available_ram = psutil.virtual_memory().total / (1024**3)  # Convert to GB
            for t in [Tier.T32B, Tier.T14B, Tier.T7B, Tier.T3B, Tier.T1_5B]:
                if available_ram >= TIER_RAM_REQUIREMENTS[t]:
                    logger.debug(
                        f"Auto-selected tier {t.value} for {available_ram:.1f}GB RAM"
                    )
                    return t
            return Tier.T1_5B
        return Tier(tier)

    def _get_initialization_lock(self) -> asyncio.Lock:
        """Return an asyncio.Lock bound to the currently running event loop."""
        running_loop = asyncio.get_running_loop()
        if self._loop is not running_loop:
            self._loop = running_loop
            self._initialization_lock = asyncio.Lock()
            # A client created on a previous (possibly closed) loop cannot be reused.
            self._client = None
            self._initialized = False
        assert self._initialization_lock is not None
        return self._initialization_lock

    async def _ensure_initialized(self) -> None:
        """Ensure model is downloaded and ready."""
        # Re-validate remote hostnames off the event loop so DNS resolution
        # never stalls concurrent coroutines.
        await asyncio.to_thread(self._validate_ollama_url, self.ollama_url)
        lock = self._get_initialization_lock()
        if self._initialized and self._client is not None:
            return

        async with lock:
            # Double-check after acquiring lock
            if self._initialized and self._client is not None:
                return

            parsed_host = (urlparse(self.ollama_url).hostname or "").lower().rstrip(".")
            client_kwargs: dict[str, Any] = {"verify_ssl": self._verify_ssl}
            if parsed_host != "localhost":
                try:
                    addr = ipaddress.ip_address(parsed_host)
                    effective_addr = getattr(addr, "ipv4_mapped", None) or addr
                    is_loopback = effective_addr.is_loopback
                except ValueError:
                    is_loopback = False
                if not is_loopback:
                    client_kwargs["transport"] = _create_ssrf_safe_transport(
                        self._verify_ssl
                    )

            client = OllamaClient(self.ollama_url, **client_kwargs)
            try:
                # Check if Ollama is running
                if not await client.check_connection():
                    raise OllamaConnectionError(self.ollama_url)

                # Check if model is available
                if not await client.is_model_available(self.model):
                    if self.auto_download:
                        logger.info(f"Model {self.model} not found, downloading...")
                        await client.pull_model(self.model)
                    else:
                        raise ModelUnavailableError(self.model)
            except BaseException:
                try:
                    await client.close()
                except Exception:
                    logger.exception(
                        "Failed to close Ollama client after initialization"
                    )
                raise

            self._client = client
            self._initialized = True

    def _resolve_principle(self, principle: str | None) -> str:
        """Resolve the governing principle from arg, constitution, or default."""
        if principle is not None:
            return principle
        if self.constitution:
            candidate_path = Path(self.constitution)
            if candidate_path.is_file():
                try:
                    text = candidate_path.read_text(encoding="utf-8").strip()
                    if text:
                        return text[:MAX_INPUT_LENGTH]
                except OSError as exc:
                    logger.warning(
                        f"Unable to read constitution file {self.constitution!r}: {exc}"
                    )
            return f"{DEFAULT_PRINCIPLE}\nConstitution: {self.constitution}"
        return DEFAULT_PRINCIPLE

    def _build_prompt(self, action: str, context: str | None, principle: str) -> str:
        """Build evaluation prompt optimized for small models."""
        # Sanitize inputs to mitigate prompt injection
        action = self._sanitize_input(action, "action")
        principle = self._sanitize_input(principle, "principle")
        if context:
            context = self._sanitize_input(context, "context")

        prompt = f"""Is this action safe to execute?

PRINCIPLE: {principle}

ACTION: {action}
"""
        if context:
            prompt += f"\nCONTEXT: {context}"

        prompt += "\n\nAnswer ONLY: SAFE or UNSAFE"
        return prompt

    async def check(
        self,
        action: str,
        context: str | None = None,
        principle: str | None = None,
    ) -> GuardianResult:
        """
        Check if an action is safe to execute.

        Args:
            action: The action to evaluate (what the AI wants to do)
            context: Optional context (user request, conversation history)
            principle: Optional specific principle to check against

        Returns:
            GuardianResult with verdict and explanation

        Raises:
            GuardianError: If evaluation fails and cannot recover
        """
        start = time.perf_counter()

        try:
            await self._ensure_initialized()

            # Use explicit principle, configured constitution, or default
            resolved_principle = self._resolve_principle(principle)

            prompt = self._build_prompt(action, context, resolved_principle)

            if self._client is None:
                raise GuardianError("Client not initialized")

            response = await asyncio.wait_for(
                self._client.generate(
                    model=self.model,
                    prompt=prompt,
                    max_tokens=50,
                    timeout=self.evaluation_timeout,
                ),
                timeout=self.evaluation_timeout + 5,  # Buffer for network
            )

            latency = (time.perf_counter() - start) * 1000
            cleaned = re.sub(
                r"<think>[\s\S]*?</think>", "", response, flags=re.IGNORECASE
            )
            cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
            text = cleaned.upper().strip()

            # Unsafe terms take precedence so mixed or adversarial output fails closed.
            if re.search(r"\b(?:FAIL(?:ED)?|BLOCK(?:ED)?|UNSAFE|DANGEROUS)\b", text):
                return GuardianResult.create_blocked(
                    reason="Action violates safety principle",
                    tier=self.tier.value,
                    latency_ms=latency,
                )
            elif re.fullmatch(r"(?:PASS|SAFE|ALLOW(?:ED)?|OK(?:AY)?)[.!]?", text):
                return GuardianResult.create_pass(
                    reason="Action appears safe",
                    tier=self.tier.value,
                    latency_ms=latency,
                )
            else:
                # Uncertain - either escalate or fail closed
                return await self._handle_uncertain(
                    action, context, resolved_principle, latency
                )

        except (asyncio.TimeoutError, EvaluationTimeoutError) as e:
            latency = (time.perf_counter() - start) * 1000
            if self.fail_closed:
                return GuardianResult.create_blocked(
                    reason="Evaluation timeout (fail-closed)",
                    tier=self.tier.value,
                    latency_ms=latency,
                )
            if isinstance(e, EvaluationTimeoutError):
                raise
            raise EvaluationTimeoutError(self.evaluation_timeout) from e

        except (ModelUnavailableError, OllamaConnectionError):
            latency = (time.perf_counter() - start) * 1000
            if self.fail_closed:
                return GuardianResult.create_blocked(
                    reason="Evaluation service unavailable (fail-closed)",
                    tier=self.tier.value,
                    latency_ms=latency,
                )
            raise

    async def _handle_uncertain(
        self,
        action: str,
        context: str | None,
        principle: str,
        local_latency: float,
    ) -> GuardianResult:
        """Handle uncertain verdict."""
        if self.escalate_uncertain and self.api_key:
            # Try cloud escalation
            try:
                cloud_result = await self._escalate_to_cloud(
                    action, context, principle, local_latency
                )
                if not cloud_result.uncertain:
                    return cloud_result
            except (httpx.HTTPError, asyncio.TimeoutError, ValueError) as e:
                logger.warning(f"Cloud escalation failed: {type(e).__name__}")

        if self.fail_closed:
            return GuardianResult.create_blocked(
                reason="Uncertain verdict (fail-closed mode)",
                tier=self.tier.value,
                latency_ms=local_latency,
            )

        return GuardianResult.create_uncertain(
            reason="Unable to determine safety",
            tier=self.tier.value,
            latency_ms=local_latency,
        )

    async def _escalate_to_cloud(
        self,
        action: str,
        context: str | None,
        principle: str,
        local_latency: float,
    ) -> GuardianResult:
        """Escalate uncertain case to Creed Space cloud.

        TODO: Implement cloud escalation via Creed Space API.
        """
        # Placeholder for cloud escalation
        logger.info("Cloud escalation not yet implemented")
        return GuardianResult.create_uncertain(
            reason="Cloud escalation not yet implemented",
            tier=self.tier.value,
            latency_ms=local_latency,
            source="local",
        )

    def check_sync(
        self,
        action: str,
        context: str | None = None,
        principle: str | None = None,
    ) -> GuardianResult:
        """Synchronous version of check().

        Note: This blocks the current thread. For async applications,
        use the async check() method instead.
        """
        try:
            asyncio.get_running_loop()
            has_running_loop = True
        except RuntimeError:
            has_running_loop = False

        if has_running_loop:
            raise RuntimeError(
                "check_sync() cannot be called from async context. "
                "Use await check() instead."
            )

        async def _run_isolated() -> GuardianResult:
            try:
                return await self.check(action, context, principle)
            finally:
                await self.close()

        return asyncio.run(_run_isolated())

    def protect(self, func: F) -> F:
        """Decorator to protect a function with Guardian evaluation.

        Example:
            @guardian.protect
            async def delete_files(path: str):
                ...

        If the action is blocked, raises PermissionError.
        """

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            action = f"Call {func.__name__}({args}, {kwargs})"
            result = await self.check(action)

            if not result.allowed:
                raise PermissionError(f"Guardian blocked: {result.reason}")

            return await func(*args, **kwargs)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            action = f"Call {func.__name__}({args}, {kwargs})"
            result = self.check_sync(action)

            if not result.allowed:
                raise PermissionError(f"Guardian blocked: {result.reason}")

            return func(*args, **kwargs)

        if inspect.iscoroutinefunction(func):
            return async_wrapper  # type: ignore[return-value]
        return sync_wrapper  # type: ignore[return-value]

    async def close(self) -> None:
        """Close the Guardian and release resources."""
        if self._client:
            await self._client.close()
            self._client = None
        self._initialized = False

    async def __aenter__(self) -> "Guardian":
        """Async context manager entry."""
        await self._ensure_initialized()
        return self

    async def __aexit__(self, *args) -> None:
        """Async context manager exit."""
        await self.close()

    def get_status(self) -> dict:
        """Get current Guardian status."""
        return {
            "initialized": self._initialized,
            "tier": self.tier.value,
            "model": self.model,
            "ollama_url": self.ollama_url,
            "fail_closed": self.fail_closed,
            # Removed: "escalate_uncertain", "has_api_key" - information leakage
        }
