"""
agents/base_agent.py

Abstract base class shared by every AI agent in the ExecuMind AI platform.
Handles Gemini communication, logging, timing, and error handling so
child agents only need to implement analyze().
"""

import time
import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

from llm.gemini_client import GeminiClient, GeminiClientError


logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class AgentExecutionError(Exception):
    """Raised when an agent fails to complete its analyze() execution."""


class BaseAgent(ABC):
    """
    Abstract parent class for all AI agents in ExecuMind AI.

    Responsibilities:
        1. Hold agent identity (agent_name, system_prompt).
        2. Reuse the shared GeminiClient singleton (never creates its own).
        3. Provide a protected `_ask_gemini` helper so child agents never
           call GeminiClient directly.
        4. Provide built-in start/finish/error logging and execution timing
           around `analyze()` via the public `run()` method.
        5. Convert low-level Gemini errors into agent-level errors.

    Child agents must implement `analyze(state)` and should call
    `self._ask_gemini(...)` instead of touching GeminiClient directly.

    Attributes:
        agent_name (str): Human-readable name of the agent.
        system_prompt (str): System instruction defining the agent's role.
    """

    def __init__(self) -> None:
        """
        Initialize the BaseAgent.

        The agent name and system prompt are automatically derived from
        the child class.
        """
        self.agent_name: str = self.__class__.__name__.replace("Agent", "")

        if not hasattr(self.__class__, "SYSTEM_PROMPT"):
            raise AgentExecutionError(
                f"{self.__class__.__name__} must define a SYSTEM_PROMPT class attribute."
            )

        self.system_prompt: str = self.__class__.SYSTEM_PROMPT
        self._client: GeminiClient = GeminiClient()
    # ------------------------------------------------------------------
    # Public execution wrapper
    # ------------------------------------------------------------------

    def run(self, state: Any) -> Any:
        """
        Execute the agent's analyze() with logging, timing, and
        centralized error handling.

        Args:
            state: Arbitrary input state passed to analyze().

        Returns:
            Whatever analyze() returns.

        Raises:
            AgentExecutionError: If analyze() raises any exception.
        """
        logger.info("Agent Started | agent=%s", self.agent_name)
        start_time = time.monotonic()

        try:
            result = self.analyze(state)
        except AgentExecutionError:
            raise
        except Exception as exc:
            logger.error(
                "Agent Error | agent=%s | error=%s", self.agent_name, exc
            )
            raise AgentExecutionError(
                f"{self.agent_name} failed during analyze(): {exc}"
            ) from exc
        finally:
            elapsed = time.monotonic() - start_time
            logger.info(
                "Agent Finished | agent=%s | execution_time=%.3fs",
                self.agent_name,
                elapsed,
            )

        return result

    # ------------------------------------------------------------------
    # Abstract contract for child agents
    # ------------------------------------------------------------------

    @abstractmethod
    def analyze(self, state: Any) -> Any:
        """
        Perform this agent's core analysis. Must be implemented by every
        child agent.

        Args:
            state: Arbitrary input state relevant to the agent's task.

        Returns:
            Agent-specific analysis result.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Protected Gemini access
    # ------------------------------------------------------------------

    def _ask_gemini(
        self,
        prompt: str,
        temperature: float = 0.3,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Send a prompt to Gemini through the shared GeminiClient.

        Child agents must use this instead of calling GeminiClient
        directly, keeping GeminiClient as the sole gateway to Gemini.

        Args:
            prompt: The user prompt to send.
            temperature: Sampling temperature for this call.
            system_prompt: Optional override for this call's system
                prompt. Defaults to this agent's own system_prompt.

        Returns:
            The generated text response from Gemini.

        Raises:
            AgentExecutionError: If the underlying Gemini call fails.
        """
        try:
            return self._client.generate(
                prompt=prompt,
                system_prompt=system_prompt or self.system_prompt,
                temperature=temperature,
            )
        except GeminiClientError as exc:
            logger.error(
                "Gemini call failed | agent=%s | error=%s", self.agent_name, exc
            )
            raise AgentExecutionError(
                f"{self.agent_name} could not get a response from Gemini: {exc}"
            ) from exc