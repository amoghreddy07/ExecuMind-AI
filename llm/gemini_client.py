"""
llm/gemini_client.py

Single gateway module between the ExecuMind AI application and Google's
Gemini models. Every agent in the system must communicate with Gemini
exclusively through the GeminiClient class defined here.
"""

import os
import time
import logging
from typing import Optional, Dict, Any

import google.generativeai as genai
from dotenv import load_dotenv


load_dotenv()

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class GeminiClientError(Exception):
    """Raised when the GeminiClient fails to initialize or generate a response."""


class GeminiClient:
    """
    A reusable, singleton gateway to Google's Gemini models.

    This class is responsible for:
        1. Loading the Gemini API key securely from environment variables.
        2. Initializing the underlying Gemini SDK exactly once, no matter
           how many times GeminiClient() is called.
        3. Allowing configurable model selection.
        4. Exposing a single public method, `generate`, that all agents
           use to communicate with Gemini, with support for per-call
           system prompts and sampling parameters.
        5. Retrying transient API failures automatically.

    The class is intentionally minimal. It contains no business logic,
    no prompt construction beyond system/user separation, no memory,
    and no output parsing -- those concerns belong to higher-level
    agent code. This keeps GeminiClient easy to extend later with
    features such as conversation history, streaming, safety settings,
    JSON mode, and additional sampling parameters (top_p, top_k,
    max_output_tokens) without breaking any existing agent that
    depends on it.

    Attributes:
        model_name (str): Name of the Gemini model in use.
    """

    DEFAULT_MODEL: str = "gemini-2.5-flash"
    MAX_RETRIES: int = 3
    BASE_BACKOFF_SECONDS: float = 1.0

    _instance: Optional["GeminiClient"] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "GeminiClient":
        """
        Enforce a singleton instance of GeminiClient.

        Regardless of how many times or where in the codebase
        GeminiClient() is called, only one underlying instance
        (and therefore one SDK initialization) is ever created.
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: Optional[str] = None) -> None:
        """
        Initialize the GeminiClient (runs only once, on first creation).

        Args:
            model_name: Optional override for the Gemini model to use.
                Defaults to GeminiClient.DEFAULT_MODEL if not provided.

        Raises:
            GeminiClientError: If the API key is missing or the SDK
                fails to initialize.
        """
        if self._initialized:
            return

        self.model_name: str = model_name or self.DEFAULT_MODEL
        self._model: Optional[genai.GenerativeModel] = None

        api_key = self._load_api_key()
        self._configure_sdk(api_key)
        self._initialize_model()

        self._initialized = True
        logger.info("GeminiClient initialized with model '%s'.", self.model_name)

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_api_key() -> str:
        """
        Load the Gemini API key from environment variables.

        Returns:
            The API key as a string.

        Raises:
            GeminiClientError: If GEMINI_API_KEY is not set.
        """
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.error("GEMINI_API_KEY not found in environment variables.")
            raise GeminiClientError(
                "GEMINI_API_KEY is missing. Set it in your .env file."
            )
        return api_key

    @staticmethod
    def _configure_sdk(api_key: str) -> None:
        """
        Configure the Gemini SDK with the provided API key.

        Args:
            api_key: The Gemini API key.

        Raises:
            GeminiClientError: If SDK configuration fails.
        """
        try:
            genai.configure(api_key=api_key)
        except Exception as exc:
            logger.error("Failed to configure Gemini SDK: %s", exc)
            raise GeminiClientError(f"Failed to configure Gemini SDK: {exc}") from exc

    def _initialize_model(self, system_prompt: Optional[str] = None) -> None:
        """
        Instantiate the underlying Gemini generative model.

        Args:
            system_prompt: Optional system instruction to bind to the model.

        Raises:
            GeminiClientError: If the model cannot be instantiated.
        """
        try:
            self._model = genai.GenerativeModel(
                self.model_name,
                system_instruction=system_prompt,
            )
        except Exception as exc:
            logger.error(
                "Failed to initialize Gemini model '%s': %s", self.model_name, exc
            )
            raise GeminiClientError(
                f"Failed to initialize Gemini model '{self.model_name}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Generation configuration
    # ------------------------------------------------------------------

    @staticmethod
    def _build_generation_config(temperature: float) -> Dict[str, Any]:
        """
        Build the generation configuration dict passed to Gemini.

        Structured as a dict (rather than scattered arguments) so future
        parameters such as top_p, top_k, max_output_tokens, and
        response_mime_type can be added here without touching generate()
        or any agent code.

        Args:
            temperature: Sampling temperature.

        Returns:
            A dict suitable for genai's generation_config argument.
        """
        return {
            "temperature": temperature,
            # Future: "top_p": ..., "top_k": ..., "max_output_tokens": ...,
            # "response_mime_type": ...
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
    ) -> str:
        """
        Send a prompt to Gemini and return the generated text.

        Args:
            prompt: The input (user) prompt to send to the model.
            system_prompt: Optional system instruction that shapes the
                model's behavior for this call (e.g. an agent's persona
                or task framing). Each agent can pass its own.
            temperature: Sampling temperature controlling randomness.
                Defaults to 0.3 for consistent, business-appropriate output.

        Returns:
            The generated text response from Gemini.

        Raises:
            GeminiClientError: If the prompt is invalid, or the API call
                fails after all retry attempts are exhausted.
        """
        self._validate_prompt(prompt)

        if system_prompt is not None:
            self._initialize_model(system_prompt=system_prompt)

        generation_config = self._build_generation_config(temperature)

        logger.info(
            "Request started | model=%s | prompt_len=%d | temperature=%s",
            self.model_name,
            len(prompt),
            temperature,
        )
        start_time = time.monotonic()

        text = self._generate_with_retry(prompt, generation_config)

        elapsed = time.monotonic() - start_time
        logger.info(
            "Request completed | response_len=%d | execution_time=%.3fs",
            len(text),
            elapsed,
        )
        return text

    # ------------------------------------------------------------------
    # Internal generation + retry logic
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_prompt(prompt: str) -> None:
        """
        Validate that the prompt is a non-empty string.

        Args:
            prompt: The prompt to validate.

        Raises:
            GeminiClientError: If the prompt is invalid. This is never
                retried since retrying will not fix a bad input.
        """
        if not prompt or not prompt.strip():
            logger.error("Empty or invalid prompt provided to generate().")
            raise GeminiClientError("Prompt must be a non-empty string.")

    def _generate_with_retry(
        self, prompt: str, generation_config: Dict[str, Any]
    ) -> str:
        """
        Call the Gemini API with automatic retry on transient failures.

        Retries up to MAX_RETRIES times with a small exponential backoff.
        Invalid-prompt errors are not retried (they are validated before
        this method is ever called).

        Args:
            prompt: The user prompt.
            generation_config: Generation configuration dict.

        Returns:
            The generated text.

        Raises:
            GeminiClientError: If all retry attempts fail.
        """
        last_error: Optional[Exception] = None

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                response = self._model.generate_content(
                    prompt, generation_config=generation_config
                )
                return self._extract_text(response)
            except Exception as exc:
                last_error = exc
                logger.error(
                    "Gemini API call failed on attempt %d/%d: %s",
                    attempt,
                    self.MAX_RETRIES,
                    exc,
                )
                if attempt < self.MAX_RETRIES:
                    backoff = self.BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                    logger.info("Retrying in %.1fs...", backoff)
                    time.sleep(backoff)

        raise GeminiClientError(
            f"Gemini API call failed after {self.MAX_RETRIES} attempts: {last_error}"
        ) from last_error

    @staticmethod
    def _extract_text(response: Any) -> str:
        """
        Extract and validate the text content from a Gemini response.

        Args:
            response: The raw response object from the Gemini SDK.

        Returns:
            The generated text.

        Raises:
            GeminiClientError: If the response has no usable text.
        """
        text = getattr(response, "text", None)
        if not text:
            logger.error("Gemini returned an empty or invalid response.")
            raise GeminiClientError("Gemini returned an empty or invalid response.")
        return text