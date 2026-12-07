"""Ollama client wrapper for Creed Guardian."""

import asyncio
import ipaddress
import json
import logging
from typing import Any
from urllib.parse import urlparse

import httpx

from creed_guardian.exceptions import (
    EvaluationTimeoutError,
    ModelUnavailableError,
    OllamaConnectionError,
)

logger = logging.getLogger(__name__)

MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB safety ceiling for API JSON responses
MAX_PULL_LINE_BYTES = 64 * 1024  # 64 KiB max NDJSON status line during pull

BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "fd00:ec2::254",
        "100.100.100.200",
        "metadata.google.internal",
        "metadata.azure.com",
    }
)

NON_GLOBAL_NETWORKS = (
    ipaddress.ip_network("100.64.0.0/10"),  # RFC 6598 Carrier-Grade NAT
    ipaddress.ip_network("198.18.0.0/15"),  # RFC 2544 benchmarking
    ipaddress.ip_network("64:ff9b::/96"),  # RFC 6052 NAT64 well-known prefix
    ipaddress.ip_network("64:ff9b:1::/48"),  # RFC 8215 NAT64 local-use prefix
    ipaddress.ip_network("2001::/32"),  # RFC 4380 Teredo
    ipaddress.ip_network("2002::/16"),  # RFC 3056 6to4
)


def is_public_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """Return True only when an IPv4/IPv6 address is globally routable and safe."""
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [address]
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            candidates.append(address.ipv4_mapped)
        if address.sixtofour is not None:
            candidates.append(address.sixtofour)
        if address.teredo is not None:
            candidates.extend(address.teredo)

    for candidate in candidates:
        if (
            not candidate.is_global
            or candidate.is_loopback
            or candidate.is_private
            or candidate.is_link_local
            or candidate.is_multicast
            or candidate.is_reserved
            or candidate.is_unspecified
            or any(candidate in net for net in NON_GLOBAL_NETWORKS)
        ):
            return False
    return True


def validate_base_url_origin(url: str) -> tuple[str, str, int | None]:
    """Validate structural origin and literal-IP safety for an Ollama base URL.

    Returns:
        Tuple of (scheme, normalized_hostname, port).
    """
    if not isinstance(url, str) or not url:
        raise ValueError("Ollama URL must be a non-empty string")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError("Ollama URL must not contain whitespace or control characters")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Invalid URL scheme: {parsed.scheme}. Use http or https.")

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError("Ollama URL must include a hostname")
    if hostname in BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked metadata endpoint: {hostname}")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Ollama URL contains an invalid port") from exc
    if port == 0:
        raise ValueError("Ollama URL contains an invalid port: 0")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Ollama URL must not include credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("Ollama URL must not include a query or fragment")
    if parsed.path not in ("", "/"):
        raise ValueError("Ollama URL must not include an API path")

    if "%" in hostname:
        raise ValueError(f"Private network URLs not allowed: {hostname}")

    if hostname == "localhost":
        return parsed.scheme, hostname, port

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        if parsed.scheme != "https":
            raise ValueError("Remote Ollama hostnames require HTTPS")
        return parsed.scheme, hostname, port

    effective_address = getattr(address, "ipv4_mapped", None) or address
    if effective_address.is_loopback:
        return parsed.scheme, hostname, port
    if not is_public_ip(address):
        raise ValueError(f"Private network URLs not allowed: {hostname}")
    if parsed.scheme != "https":
        raise ValueError("Remote Ollama endpoints require HTTPS")

    return parsed.scheme, hostname, port


class OllamaClient:
    """Async client for Ollama API.

    Handles model checking, downloading, and inference.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        verify_ssl: bool | str = True,
    ):
        """Initialize the Ollama client.

        Args:
            base_url: Ollama server URL (default: http://localhost:11434)
            verify_ssl: True (default), False, or path to CA bundle
        """
        validate_base_url_origin(base_url)
        self.base_url = base_url.rstrip("/")
        self._verify_ssl = verify_ssl
        self._http_client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    @staticmethod
    async def _validate_response(response: httpx.Response) -> None:
        """Guard against decompression bombs and oversized responses before decoding."""
        raw_encoding = response.headers.get("content-encoding", "").strip().lower()
        if raw_encoding and raw_encoding != "identity":
            await response.aclose()
            raise httpx.DecodingError(
                f"Unexpected Content-Encoding from Ollama endpoint: {raw_encoding}",
                request=response.request,
            )

        is_pull = response.request.url.path.endswith("/api/pull")
        content_length_header = response.headers.get("content-length")
        if not is_pull and content_length_header is not None:
            try:
                content_length = int(content_length_header)
            except ValueError as exc:
                await response.aclose()
                raise httpx.DecodingError(
                    "Invalid Content-Length header from Ollama endpoint",
                    request=response.request,
                ) from exc
            if content_length < 0 or content_length > MAX_RESPONSE_BYTES:
                await response.aclose()
                raise httpx.DecodingError(
                    "Ollama response exceeds maximum allowed size",
                    request=response.request,
                )

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client bound to the active event loop."""
        current_loop = asyncio.get_running_loop()
        if (
            self._http_client is not None
            and not self._http_client.is_closed
            and self._client_loop is not current_loop
        ):
            stale_client = self._http_client
            self._http_client = None
            self._client_loop = None
            try:
                await stale_client.aclose()
            except RuntimeError:
                pass

        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=30.0,
                verify=self._verify_ssl,
                trust_env=False,
                follow_redirects=False,
                headers={"Accept-Encoding": "identity"},
                event_hooks={"response": [self._validate_response]},
            )
            self._client_loop = current_loop
        return self._http_client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._http_client and not self._http_client.is_closed:
            client = self._http_client
            self._http_client = None
            self._client_loop = None
            try:
                await client.aclose()
            except RuntimeError:
                pass
        else:
            self._http_client = None
            self._client_loop = None

    async def check_connection(self) -> bool:
        """Check if Ollama server is reachable.

        Returns:
            True if Ollama is reachable, False otherwise.
        """
        try:
            client = await self._get_client()
            resp = await client.get(f"{self.base_url}/api/tags", timeout=5.0)
            return resp.status_code == 200
        except httpx.RequestError:
            return False

    async def list_models(self) -> list[str]:
        """List available models in Ollama.

        Returns:
            List of model names.

        Raises:
            OllamaConnectionError: If Ollama is not reachable.
        """
        try:
            client = await self._get_client()
            resp = await client.get(f"{self.base_url}/api/tags", timeout=10.0)
            if resp.status_code != 200:
                raise OllamaConnectionError(
                    self.base_url, f"Unexpected status: {resp.status_code}"
                )
            raw_content = getattr(resp, "content", b"")
            if isinstance(raw_content, (bytes, bytearray)) and (
                len(raw_content) > MAX_RESPONSE_BYTES
            ):
                raise OllamaConnectionError(
                    self.base_url, "Response from model list endpoint exceeds size cap"
                )
            try:
                data = resp.json()
                models = data["models"]
                if not isinstance(models, list) or not all(
                    isinstance(item, dict) and isinstance(item.get("name"), str)
                    for item in models
                ):
                    raise ValueError("Invalid model list")
            except (KeyError, TypeError, ValueError) as e:
                raise OllamaConnectionError(
                    self.base_url, "Invalid response from model list endpoint"
                ) from e
            return [item["name"] for item in models]
        except httpx.RequestError as e:
            raise OllamaConnectionError(self.base_url) from e

    async def is_model_available(self, model: str) -> bool:
        """Check if a specific model is available.

        Args:
            model: Model name (e.g., "qwen2.5:1.5b")

        Returns:
            True if model is available.
        """
        models = await self.list_models()
        if ":" in model:
            return model in models
        return any(m.split(":", 1)[0] == model for m in models)

    async def pull_model(
        self,
        model: str,
        timeout: float = 600.0,
        progress_callback: Any | None = None,
    ) -> bool:
        """Download a model from Ollama registry.

        Args:
            model: Model name to pull
            timeout: Timeout in seconds (default: 10 minutes)
            progress_callback: Optional callback for progress updates

        Returns:
            True if successful.

        Raises:
            ModelUnavailableError: If model cannot be downloaded.
        """
        logger.info(f"Downloading model {model}...")
        try:
            client = await self._get_client()
            saw_status = False
            async with client.stream(
                "POST",
                f"{self.base_url}/api/pull",
                json={"name": model},
                timeout=timeout,
            ) as resp:
                if resp.status_code != 200:
                    raise ModelUnavailableError(
                        model, f"Failed to pull: HTTP {resp.status_code}"
                    )

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if len(line) > MAX_PULL_LINE_BYTES:
                        raise ModelUnavailableError(
                            model, "Ollama returned an oversized pull status line"
                        )
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ModelUnavailableError(
                            model, "Ollama returned a malformed pull response"
                        ) from exc
                    if not isinstance(data, dict):
                        raise ModelUnavailableError(
                            model, "Ollama returned an invalid pull response"
                        )
                    saw_status = True
                    stream_error = data.get("error")
                    if isinstance(stream_error, str) and stream_error.strip():
                        raise ModelUnavailableError(model, stream_error.strip())
                    if progress_callback:
                        progress_callback(data)

            if not saw_status:
                raise ModelUnavailableError(
                    model, "Ollama returned an empty pull response"
                )

            logger.info(f"Model {model} downloaded successfully")
            return True
        except httpx.TimeoutException as e:
            raise ModelUnavailableError(
                model, f"Download timed out after {timeout}s"
            ) from e
        except httpx.RequestError as e:
            raise OllamaConnectionError(self.base_url) from e

    async def generate(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 50,
        timeout: float = 30.0,
        temperature: float = 0.0,
    ) -> str:
        """Generate text using a model.

        Args:
            model: Model to use
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            timeout: Timeout in seconds
            temperature: Sampling temperature (default: 0.0 for deterministic checks)

        Returns:
            Generated text.

        Raises:
            ModelUnavailableError: If model is not available.
            EvaluationTimeoutError: If generation times out.
        """
        try:
            client = await self._get_client()
            resp = await client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": temperature,
                    },
                },
                timeout=timeout,
            )

            if resp.status_code == 404:
                raise ModelUnavailableError(model)
            if resp.status_code != 200:
                raise OllamaConnectionError(
                    self.base_url, f"Generation failed: HTTP {resp.status_code}"
                )

            raw_content = getattr(resp, "content", b"")
            if isinstance(raw_content, (bytes, bytearray)) and (
                len(raw_content) > MAX_RESPONSE_BYTES
            ):
                raise OllamaConnectionError(
                    self.base_url, "Response from generation endpoint exceeds size cap"
                )

            try:
                data = resp.json()
                response = data["response"]
                if not isinstance(response, str):
                    raise ValueError("Invalid generated response")
            except (KeyError, TypeError, ValueError) as e:
                raise OllamaConnectionError(
                    self.base_url, "Invalid response from generation endpoint"
                ) from e
            return response

        except httpx.TimeoutException as e:
            raise EvaluationTimeoutError(timeout) from e
        except httpx.RequestError as e:
            raise OllamaConnectionError(self.base_url) from e

    async def __aenter__(self) -> "OllamaClient":
        """Async context manager entry."""
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Async context manager exit."""
        await self.close()


# Synchronous wrapper for convenience
class OllamaClientSync:
    """Synchronous wrapper for OllamaClient."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        verify_ssl: bool | str = True,
    ):
        self._async_client = OllamaClient(base_url, verify_ssl=verify_ssl)

    def _run(self, coro: Any) -> Any:
        """Run coroutine synchronously and release loop-bound transports."""
        try:
            asyncio.get_running_loop()
            close = getattr(coro, "close", None)
            if close is not None:
                close()
            raise RuntimeError(
                "Cannot use sync client from async context. Use OllamaClient instead."
            )
        except RuntimeError as e:
            if "no running event loop" in str(e):

                async def _runner() -> Any:
                    try:
                        return await coro
                    finally:
                        await self._async_client.close()

                return asyncio.run(_runner())
            raise

    def check_connection(self) -> bool:
        return self._run(self._async_client.check_connection())

    def list_models(self) -> list[str]:
        return self._run(self._async_client.list_models())

    def is_model_available(self, model: str) -> bool:
        return self._run(self._async_client.is_model_available(model))

    def pull_model(self, model: str, timeout: float = 600.0) -> bool:
        return self._run(self._async_client.pull_model(model, timeout))

    def generate(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 50,
        timeout: float = 30.0,
        temperature: float = 0.0,
    ) -> str:
        return self._run(
            self._async_client.generate(
                model, prompt, max_tokens, timeout, temperature=temperature
            )
        )

    def close(self) -> None:
        self._run(self._async_client.close())

    def __enter__(self) -> "OllamaClientSync":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
