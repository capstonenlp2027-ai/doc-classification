import importlib.util

from app.utils.errors import AppError

DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.2
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_REASONING_FORMAT = "hidden"

_PLACEHOLDER_MARKERS = (
    "your-groq-api-key",
    "your_groq_api_key",
    "placeholder",
    "changeme",
)


def is_groq_sdk_installed():
    return importlib.util.find_spec("groq") is not None


def is_groq_configured(config):
    """Return True if GROQ_API_KEY is present and not an unchanged placeholder."""
    key = (config.get("GROQ_API_KEY") or "").strip()
    if not key:
        return False
    lowered = key.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return False
    return True


class GroqService:
    """Reusable wrapper around the official Groq Python SDK.

    - Reads credentials solely from backend config (`backend/.env`).
    - Never logs or returns API keys, prompts, document text, or raw tracebacks.
    - Enforces request timeouts and maps SDK errors to clean AppError responses.
    """

    def __init__(
        self,
        api_key,
        model_name=DEFAULT_GROQ_MODEL,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        max_tokens=DEFAULT_MAX_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
        reasoning_effort=DEFAULT_REASONING_EFFORT,
        reasoning_format=DEFAULT_REASONING_FORMAT,
        client=None,
    ):
        self._api_key = (api_key or "").strip()
        self.model_name = (model_name or DEFAULT_GROQ_MODEL).strip()
        self.timeout_seconds = float(timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
        self.max_tokens = int(max_tokens or DEFAULT_MAX_TOKENS)
        self.temperature = float(
            DEFAULT_TEMPERATURE if temperature is None else temperature
        )
        self.reasoning_effort = (
            DEFAULT_REASONING_EFFORT if reasoning_effort is None else str(reasoning_effort).strip()
        )
        self.reasoning_format = (
            DEFAULT_REASONING_FORMAT if reasoning_format is None else str(reasoning_format).strip()
        )
        self._client = client

    @classmethod
    def from_config(cls, config):
        return cls(
            api_key=config.get("GROQ_API_KEY", ""),
            model_name=config.get("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            timeout_seconds=config.get("GROQ_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS),
            max_tokens=config.get("GROQ_MAX_TOKENS", DEFAULT_MAX_TOKENS),
            temperature=config.get("GROQ_TEMPERATURE", DEFAULT_TEMPERATURE),
            reasoning_effort=config.get("GROQ_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
            reasoning_format=config.get("GROQ_REASONING_FORMAT", DEFAULT_REASONING_FORMAT),
        )

    def is_configured(self):
        return is_groq_configured({"GROQ_API_KEY": self._api_key})

    def _get_client(self):
        if self._client is not None:
            return self._client

        if not self.is_configured():
            raise AppError(
                "Groq API key is not configured on the backend server.",
                status_code=503,
                code="GROQ_NOT_CONFIGURED",
            )

        if not is_groq_sdk_installed():
            raise AppError(
                "Groq Python SDK is not installed on the backend server.",
                status_code=503,
                code="GROQ_SDK_MISSING",
            )

        try:
            from groq import Groq

            self._client = Groq(
                api_key=self._api_key,
                timeout=self.timeout_seconds,
                max_retries=1,
            )
            return self._client
        except Exception:
            raise AppError(
                "Failed to initialize Groq client.",
                status_code=503,
                code="GROQ_INIT_FAILED",
            ) from None

    def generate_answer(self, system_prompt, user_prompt):
        """Send a single-turn grounded RAG prompt to Groq and return clean text.

        Never leaks API keys, raw exception strings, or document contents on error.
        """
        if not system_prompt or not isinstance(system_prompt, str):
            raise AppError(
                "System prompt must be a non-empty string.",
                status_code=400,
                code="INVALID_PROMPT",
            )
        if not user_prompt or not isinstance(user_prompt, str):
            raise AppError(
                "User prompt must be a non-empty string.",
                status_code=400,
                code="INVALID_PROMPT",
            )

        client = self._get_client()

        create_kwargs = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
        }
        if "gpt-oss" in self.model_name.lower():
            if self.reasoning_effort:
                create_kwargs["reasoning_effort"] = self.reasoning_effort
            if self.reasoning_format:
                create_kwargs["reasoning_format"] = self.reasoning_format

        try:
            response = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            raise self._map_sdk_error(exc) from None

        return self._extract_text(response)

    @staticmethod
    def _extract_text(response):
        """Validate and extract assistant text from a Groq chat completion response."""
        choices = getattr(response, "choices", None)
        if not choices or not isinstance(choices, (list, tuple)):
            raise AppError(
                "Groq returned an invalid or empty response.",
                status_code=502,
                code="GROQ_INVALID_RESPONSE",
            )

        first = choices[0]
        message = getattr(first, "message", None)
        content = getattr(message, "content", None) if message is not None else None

        if not isinstance(content, str) or not content.strip():
            raise AppError(
                "Groq returned an empty answer.",
                status_code=502,
                code="GROQ_INVALID_RESPONSE",
            )

        return content.strip()

    @staticmethod
    def _map_sdk_error(exc):
        """Map Groq SDK / HTTP exceptions to safe, consistent AppError values."""
        exc_name = exc.__class__.__name__.lower()

        if "ratelimit" in exc_name:
            return AppError(
                "Groq API rate limit reached. Please try again shortly.",
                status_code=429,
                code="GROQ_RATE_LIMITED",
            )
        if "timeout" in exc_name:
            return AppError(
                "Groq API request timed out. Please try again.",
                status_code=504,
                code="GROQ_TIMEOUT",
            )
        if "connection" in exc_name or "network" in exc_name:
            return AppError(
                "Unable to connect to the Groq API. Please check network connectivity.",
                status_code=502,
                code="GROQ_NETWORK_ERROR",
            )
        if "authentication" in exc_name or "permission" in exc_name:
            return AppError(
                "Groq API authentication failed. Please verify backend configuration.",
                status_code=502,
                code="GROQ_AUTH_FAILED",
            )
        if "notfound" in exc_name:
            return AppError(
                "Configured Groq model was not found or is unavailable.",
                status_code=502,
                code="GROQ_MODEL_UNAVAILABLE",
            )
        if isinstance(exc, AppError):
            return exc
        return AppError(
            "Groq API failed to generate a response.",
            status_code=502,
            code="GROQ_API_ERROR",
        )
