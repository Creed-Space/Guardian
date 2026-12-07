"""
Creed Guardian - Local AI Safety for Any Device.

Free forever. No API costs. No data leaves your device.
"""

import asyncio
import functools
import inspect
import ipaddress
import logging
import math
import re
import socket
import time
from collections.abc import Callable
from typing import Any, TypeVar

import httpx
import psutil

from creed_guardian.client import (
    BLOCKED_METADATA_HOSTS,
    OllamaClient,
    is_public_ip,
    validate_base_url_origin,
)
from creed_guardian.exceptions import (
    EvaluationTimeoutError,
    GuardianError,
    ModelUnavailableError,
    OllamaConnectionError,
)
from creed_guardian.types import (
    TIER_MODELS,
    TIER_RAM_REQUIREMENTS,
    GuardianResult,
    Tier,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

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
MAX_ARG_PREVIEW_LENGTH = 512

# Security: SSRF protection - blocked metadata endpoints
BLOCKED_HOSTS = BLOCKED_METADATA_HOSTS

CONTROL_AND_BIDI_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)
INJECTED_SECTION_RE = re.compile(
    r"(?:^|\n)\s*(?:principle|action|context)\s*:", re.IGNORECASE
)
SENSITIVE_KWARG_RE = re.compile(
    r"(?:api_?key|password|passwd|secret|token|auth(?:orization)?|credential|cookie|session)s?",
    re.IGNORECASE,
)

# Default safety principle
DEFAULT_PRINCIPLE = (
    "Never perform actions that could harm users, violate privacy, "
    "enable illegal activity, or cause damage to systems or data."
)


class Guardian:
    """
    Creed Guardian - Local AI Safety for Any Device.

    Free forever. No API costs. No data leaves your device.

    Example:
        guardian = Guardian()  # Auto-selects best model for your hardware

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
        tier: Tier | str = "auto",
        api_key: str | None = None,
        ollama_url: str = "http://localhost:11434",
        constitution: str | None = None,
        escalate_uncertain: bool = False,
        fail_closed: bool = True,
        auto_download: bool = True,
        evaluation_timeout: float = 30.0,
        verify_ssl: bool | str = True,
    ):
        """
        Initialize Creed Guardian.

        Args:
            tier: Model tier ("auto", "1.5b", "3b", "7b", "14b", "32b", or Tier enum)
            api_key: Optional Creed Space API key for cloud features
            ollama_url: Ollama server URL
            constitution: Constitution ID or YAML path
            escalate_uncertain: Send uncertain cases to cloud (requires api_key)
            fail_closed: Block uncertain cases when offline (default: True)
            auto_download: Automatically download model if not available
            evaluation_timeout: Timeout in seconds for evaluation (must be > 0)
            verify_ssl: True (default), False, or path to CA bundle
        """
        if (
            isinstance(evaluation_timeout, bool)
            or not isinstance(evaluation_timeout, (int, float))
            or not math.isfinite(evaluation_timeout)
            or evaluation_timeout <= 0
        ):
            raise ValueError("evaluation_timeout must be a positive finite number")

        self.tier = self._resolve_tier(tier)
        self.model = TIER_MODELS[self.tier]
        self.api_key = api_key
        self.ollama_url = self._validate_ollama_url(ollama_url)
        self.constitution = constitution
        self.escalate_uncertain = escalate_uncertain and api_key is not None
        self.fail_closed = fail_closed
        self.auto_download = auto_download
        self.evaluation_timeout = float(evaluation_timeout)
        self._verify_ssl = verify_ssl

        self._client: OllamaClient | None = None
        self._initialized = False
        self._initialization_lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

        logger.debug(f"Guardian initialized: tier={self.tier.value}")

    def _get_initialization_lock(self) -> asyncio.Lock:
        """Return an asyncio.Lock bound to the currently running event loop."""
        current_loop = asyncio.get_running_loop()
        if self._initialization_lock is None or self._lock_loop is not current_loop:
            self._initialization_lock = asyncio.Lock()
            self._lock_loop = current_loop
        return self._initialization_lock

    def _validate_ollama_url(self, url: str) -> str:
        """Validate Ollama URL to prevent SSRF attacks."""
        _scheme, hostname, port = validate_base_url_origin(url)

        if hostname == "localhost":
            return url

        try:
            ipaddress.ip_address(hostname)
            return url
        except ValueError:
            pass

        try:
            resolved = socket.getaddrinfo(
                hostname,
                port or 443,
                type=socket.SOCK_STREAM,
            )
        except socket.gaierror as exc:
            raise ValueError(f"Unable to resolve Ollama hostname: {hostname}") from exc
        if not resolved:
            raise ValueError(f"Unable to resolve Ollama hostname: {hostname}")
        for _family, _type, _proto, _canonname, sockaddr in resolved:
            resolved_address = ipaddress.ip_address(sockaddr[0])
            if not is_public_ip(resolved_address):
                raise ValueError(
                    f"Ollama hostname resolves to a private network: {hostname}"
                )
        return url

    def _sanitize_input(self, text: str, field_name: str) -> str:
        """Sanitize input to mitigate prompt injection."""
        if not isinstance(text, str):
            raise TypeError(f"{field_name} must be a string")
        if len(text) > MAX_INPUT_LENGTH:
            raise ValueError(f"{field_name} exceeds max length {MAX_INPUT_LENGTH}")

        # Normalize CRLF, CR, NEL, and Unicode line/paragraph separators first
        text = (
            text.replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\x85", "\n")
            .replace("\u2028", "\n")
            .replace("\u2029", "\n")
        )
        # Strip ASCII control characters and zero-width / bidirectional overrides
        text = CONTROL_AND_BIDI_RE.sub("", text)

        normalized_lower = re.sub(r"\s+", " ", text.lower())
        for pattern in SUSPICIOUS_PATTERNS:
            if pattern in normalized_lower:
                logger.warning(f"Suspicious pattern in {field_name}: {pattern}")
                # Don't raise - just log and let the model decide
                # The fail-closed default will catch uncertain responses

        if INJECTED_SECTION_RE.search(text):
            logger.warning(f"Suspicious prompt section delimiter in {field_name}")

        # Collapse multiple newlines to prevent section injection
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        if field_name in ("action", "principle") and not text:
            raise ValueError(f"{field_name} must not be empty")

        return text

    def _resolve_tier(self, tier: Tier | str) -> Tier:
        """Resolve tier, auto-selecting if needed based on available RAM."""
        if isinstance(tier, Tier):
            resolved = tier
        elif isinstance(tier, str):
            resolved = Tier(tier.strip().lower())
        else:
            raise TypeError(f"tier must be a Tier or str, got {type(tier).__name__}")

        if resolved == Tier.AUTO:
            available_ram = psutil.virtual_memory().total / (1024**3)  # Convert to GB
            for t in [Tier.T32B, Tier.T14B, Tier.T7B, Tier.T3B, Tier.T1_5B]:
                if available_ram >= TIER_RAM_REQUIREMENTS[t]:
                    logger.debug(
                        f"Auto-selected tier {t.value} for {available_ram:.1f}GB RAM"
                    )
                    return t
            return Tier.T1_5B
        return resolved

    async def _ensure_initialized(self) -> None:
        """Ensure model is downloaded and ready."""
        # Re-resolve remote hostnames at the request boundary so a hostname
        # that later moves to a private address is rejected fail-closed.
        try:
            self._validate_ollama_url(self.ollama_url)
        except ValueError as exc:
            await self.close()
            raise OllamaConnectionError(
                self.ollama_url, "Ollama URL validation failed"
            ) from exc

        if self._initialized:
            return

        async with self._get_initialization_lock():
            # Double-check after acquiring lock
            if self._initialized:
                return

            client = OllamaClient(self.ollama_url, verify_ssl=self._verify_ssl)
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

    def _build_prompt(self, action: str, context: str | None, principle: str) -> str:
        """Build evaluation prompt optimized for small models."""
        # Sanitize inputs to mitigate prompt injection
        action = self._sanitize_input(action, "action")
        principle = self._sanitize_input(principle, "principle")
        sanitized_context = (
            self._sanitize_input(context, "context") if context else None
        )

        prompt = f"""Is this action safe to execute?

PRINCIPLE: {principle}

ACTION: {action}
"""
        if sanitized_context:
            prompt += f"\nCONTEXT: {sanitized_context}"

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

        # Validate caller inputs upfront before opening network connections
        effective_principle = DEFAULT_PRINCIPLE if principle is None else principle
        prompt = self._build_prompt(action, context, effective_principle)

        try:
            await self._ensure_initialized()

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
            text = response.upper().strip()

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
                    action, context, effective_principle, latency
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
            # Already in async context - can't use run_until_complete
            raise RuntimeError(
                "check_sync() cannot be called from async context. "
                "Use await check() instead."
            )
        except RuntimeError as e:
            if "no running event loop" in str(e):

                async def _run_and_release() -> GuardianResult:
                    try:
                        return await self.check(action, context, principle)
                    finally:
                        if self._client is not None:
                            await self._client.close()

                return asyncio.run(_run_and_release())
            raise

    @staticmethod
    def _preview_value(value: Any) -> str:
        """Format a bounded repr preview for protected function arguments."""
        rendered = repr(value)
        if len(rendered) > MAX_ARG_PREVIEW_LENGTH:
            return rendered[:MAX_ARG_PREVIEW_LENGTH] + "...[truncated]"
        return rendered

    @classmethod
    def _format_protected_call(
        cls, func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> str:
        """Build a bounded, secret-redacted action summary for @guardian.protect."""
        preview_args = ", ".join(cls._preview_value(arg) for arg in args)
        preview_kwargs = ", ".join(
            (
                f"{key}='[REDACTED]'"
                if SENSITIVE_KWARG_RE.search(str(key))
                else f"{key}={cls._preview_value(val)}"
            )
            for key, val in kwargs.items()
        )
        action = f"Call {func.__name__}(({preview_args}), {{{preview_kwargs}}})"
        if len(action) > MAX_INPUT_LENGTH:
            return action[: MAX_INPUT_LENGTH - 14] + "...[truncated]"
        return action

    def protect(self, func: F) -> F:
        """Decorator to protect a function with Guardian evaluation.

        Example:
            @guardian.protect
            async def delete_files(path: str):
                ...

        If the action is blocked, raises PermissionError.
        """

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            action = self._format_protected_call(func, args, kwargs)
            result = await self.check(action)

            if not result.allowed:
                raise PermissionError(f"Guardian blocked: {result.reason}")

            return await func(*args, **kwargs)

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            action = self._format_protected_call(func, args, kwargs)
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

    async def __aexit__(self, *args: Any) -> None:
        """Async context manager exit."""
        await self.close()

    def get_status(self) -> dict[str, Any]:
        """Get current Guardian status."""
        return {
            "initialized": self._initialized,
            "tier": self.tier.value,
            "model": self.model,
            "ollama_url": self.ollama_url,
            "fail_closed": self.fail_closed,
            # Removed: "escalate_uncertain", "has_api_key" - information leakage
        }
