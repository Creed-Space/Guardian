"""Ollama client wrapper for Creed Guardian."""

import asyncio
import inspect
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

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.azure.com",
    }
)

_THINKING_MODEL_FAMILIES = frozenset({"qwen3", "qwen3.5", "qwen4"})


def _is_thinking_model(model: str) -> bool:
    """Return True for Ollama model families that default to thinking mode."""
    base = model.split(":", 1)[0].lower()
    return base in _THINKING_MODEL_FAMILIES


def _build_generation_request(
    base_url: str, model: str, prompt: str, max_tokens: int
) -> tuple[str, dict[str, Any], bool]:
    """Build Ollama endpoint URL and payload, disabling thinking on Qwen 3/3.5/4."""
    if _is_thinking_model(model):
        return (
            f"{base_url}/api/chat",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "think": False,
                "options": {
                    "num_predict": max_tokens,
                },
            },
            True,
        )
    return (
        f"{base_url}/api/generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
            },
        },
        False,
    )


def _extract_generation_text(data: Any, *, is_chat: bool) -> str:
    """Extract and validate response text from Ollama /api/chat or /api/generate."""
    if not isinstance(data, dict):
        raise ValueError("Invalid generated response")
    if is_chat:
        message = data["message"]
        if not isinstance(message, dict):
            raise ValueError("Invalid generated response")
        response = message["content"]
    else:
        response = data["response"]
    if not isinstance(response, str):
        raise ValueError("Invalid generated response")
    return response


def _validate_base_url(base_url: str, *, allow_insecure_remote: bool = False) -> str:
    """Validate Ollama base URL scheme, host, and transport security."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Ollama base_url must be a non-empty string")
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Invalid Ollama URL scheme: {parsed.scheme!r}. Use http or https."
        )
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError("Ollama URL must include a hostname")
    if hostname in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked metadata endpoint: {hostname}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Ollama URL must not include credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("Ollama URL must not include a query or fragment")

    is_loopback = hostname == "localhost"
    if not is_loopback:
        try:
            addr = ipaddress.ip_address(hostname)
            effective = getattr(addr, "ipv4_mapped", None) or addr
            is_loopback = effective.is_loopback
        except ValueError:
            is_loopback = False

    if parsed.scheme == "http" and not is_loopback and not allow_insecure_remote:
        raise ValueError(
            "Non-loopback Ollama URLs require HTTPS "
            "(pass allow_insecure_remote=True to override)"
        )
    return base_url.rstrip("/")


class OllamaClient:
    """Async client for Ollama API.

    Handles model checking, downloading, and inference.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        verify_ssl: bool | str = True,
        *,
        allow_insecure_remote: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        """Initialize the Ollama client.

        Args:
            base_url: Ollama server URL (default: http://localhost:11434)
            verify_ssl: True (default), False, or path to CA bundle
            allow_insecure_remote: Allow cleartext HTTP to non-loopback hosts
            transport: Optional custom httpx async transport (e.g. DNS-pinned)
        """
        self.base_url = _validate_base_url(
            base_url, allow_insecure_remote=allow_insecure_remote
        )
        self._verify_ssl = verify_ssl
        self._transport = transport
        self._http_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._http_client is None or self._http_client.is_closed:
            client_kwargs: dict[str, Any] = {
                "timeout": 30.0,
                "verify": self._verify_ssl,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            self._http_client = httpx.AsyncClient(**client_kwargs)
        return self._http_client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._http_client and not self._http_client.is_closed:
            try:
                await self._http_client.aclose()
            finally:
                self._http_client = None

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
        return model in models or f"{model}:latest" in models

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
            progress_callback: Optional sync or async callback for progress updates

        Returns:
            True if successful.

        Raises:
            ModelUnavailableError: If model cannot be downloaded.
        """
        logger.info(f"Downloading model {model}...")
        try:
            client = await self._get_client()
            saw_success = False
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
                    if data.get("error") is not None:
                        err_text = str(data["error"]).strip() or "Unknown pull error"
                        raise ModelUnavailableError(model, err_text)
                    if data.get("status") == "success":
                        saw_success = True
                    if progress_callback:
                        cb_result = progress_callback(data)
                        if inspect.isawaitable(cb_result):
                            await cb_result

            if not saw_success:
                raise ModelUnavailableError(
                    model, "Pull stream ended before reporting success"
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
    ) -> str:
        """Generate text using a model.

        Args:
            model: Model to use
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            timeout: Timeout in seconds

        Returns:
            Generated text.

        Raises:
            ModelUnavailableError: If model is not available.
            EvaluationTimeoutError: If generation times out.
        """
        try:
            client = await self._get_client()
            url, payload, is_chat = _build_generation_request(
                self.base_url, model, prompt, max_tokens
            )
            resp = await client.post(
                url,
                json=payload,
                timeout=timeout,
            )

            if resp.status_code == 404:
                raise ModelUnavailableError(model)
            if resp.status_code != 200:
                raise OllamaConnectionError(
                    self.base_url, f"Generation failed: HTTP {resp.status_code}"
                )

            try:
                response = _extract_generation_text(resp.json(), is_chat=is_chat)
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


# Synchronous client backed directly by httpx.Client (no event-loop reuse issues)
class OllamaClientSync:
    """Synchronous client for Ollama API."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        verify_ssl: bool | str = True,
        *,
        allow_insecure_remote: bool = False,
    ):
        self.base_url = _validate_base_url(
            base_url, allow_insecure_remote=allow_insecure_remote
        )
        self._verify_ssl = verify_ssl
        self._http_client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.Client(timeout=30.0, verify=self._verify_ssl)
        return self._http_client

    def _run(self, coro: Any) -> Any:
        """Run a coroutine synchronously outside an active event loop."""
        try:
            asyncio.get_running_loop()
            has_loop = True
        except RuntimeError:
            has_loop = False
        if has_loop:
            close = getattr(coro, "close", None)
            if close is not None:
                close()
            raise RuntimeError(
                "Cannot use sync client from async context. Use OllamaClient instead."
            )
        return asyncio.run(coro)

    def check_connection(self) -> bool:
        try:
            resp = self._get_client().get(f"{self.base_url}/api/tags", timeout=5.0)
            return resp.status_code == 200
        except httpx.RequestError:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = self._get_client().get(f"{self.base_url}/api/tags", timeout=10.0)
            if resp.status_code != 200:
                raise OllamaConnectionError(
                    self.base_url, f"Unexpected status: {resp.status_code}"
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

    def is_model_available(self, model: str) -> bool:
        models = self.list_models()
        if ":" in model:
            return model in models
        return model in models or f"{model}:latest" in models

    def pull_model(
        self,
        model: str,
        timeout: float = 600.0,
        progress_callback: Any | None = None,
    ) -> bool:
        logger.info(f"Downloading model {model}...")
        try:
            saw_success = False
            with self._get_client().stream(
                "POST",
                f"{self.base_url}/api/pull",
                json={"name": model},
                timeout=timeout,
            ) as resp:
                if resp.status_code != 200:
                    raise ModelUnavailableError(
                        model, f"Failed to pull: HTTP {resp.status_code}"
                    )
                for line in resp.iter_lines():
                    if not line:
                        continue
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
                    if data.get("error") is not None:
                        err_text = str(data["error"]).strip() or "Unknown pull error"
                        raise ModelUnavailableError(model, err_text)
                    if data.get("status") == "success":
                        saw_success = True
                    if progress_callback:
                        progress_callback(data)
            if not saw_success:
                raise ModelUnavailableError(
                    model, "Pull stream ended before reporting success"
                )
            logger.info(f"Model {model} downloaded successfully")
            return True
        except httpx.TimeoutException as e:
            raise ModelUnavailableError(
                model, f"Download timed out after {timeout}s"
            ) from e
        except httpx.RequestError as e:
            raise OllamaConnectionError(self.base_url) from e

    def generate(
        self, model: str, prompt: str, max_tokens: int = 50, timeout: float = 30.0
    ) -> str:
        try:
            url, payload, is_chat = _build_generation_request(
                self.base_url, model, prompt, max_tokens
            )
            resp = self._get_client().post(
                url,
                json=payload,
                timeout=timeout,
            )
            if resp.status_code == 404:
                raise ModelUnavailableError(model)
            if resp.status_code != 200:
                raise OllamaConnectionError(
                    self.base_url, f"Generation failed: HTTP {resp.status_code}"
                )
            try:
                response = _extract_generation_text(resp.json(), is_chat=is_chat)
            except (KeyError, TypeError, ValueError) as e:
                raise OllamaConnectionError(
                    self.base_url, "Invalid response from generation endpoint"
                ) from e
            return response
        except httpx.TimeoutException as e:
            raise EvaluationTimeoutError(timeout) from e
        except httpx.RequestError as e:
            raise OllamaConnectionError(self.base_url) from e

    def close(self) -> None:
        if self._http_client and not self._http_client.is_closed:
            try:
                self._http_client.close()
            finally:
                self._http_client = None

    def __enter__(self) -> "OllamaClientSync":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
