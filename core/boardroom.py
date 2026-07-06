"""
core/boardroom.py

Boardroom: central coordination layer for ExecuMind AI.

The Boardroom represents the executive meeting room where all agent
outputs are collected, tracked, and shared. It performs no AI analysis,
makes no Gemini calls, and makes no business decisions -- it exists
purely to coordinate access to a single WorkflowState on behalf of the
Orchestrator and the agents.
"""

import logging
from typing import Dict, List, Optional

from core.state import WorkflowState

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class BoardroomError(Exception):
    """Raised when the Boardroom receives an invalid request."""


# Canonical, ordered list of agent names known to the Boardroom, along
# with the WorkflowState attribute that holds each agent's result.
# Extending the pipeline with a new agent (e.g. LegalAgent, HRAgent)
# only requires adding a new entry here.
AGENT_RESULT_FIELDS: Dict[str, str] = {
    "Finance": "finance_result",
    "Market": "market_result",
    "Customer": "customer_result",
    "Operations": "operations_result",
    "Risk": "risk_result",
    "Strategy": "strategy_result",
    "Debate": "debate_result",
    "Report": "final_report",
}


class Boardroom:
    """
    Central coordination layer between the Orchestrator and all agents.

    The Boardroom holds a reference to a single WorkflowState and
    exposes lightweight, read-oriented helper methods for:
        - retrieving a specific agent's result
        - checking whether an agent has completed
        - listing completed and pending agents
        - recording board-level events
        - retrieving the execution log

    The Boardroom never modifies agent outputs and never mutates
    WorkflowState fields beyond appending log/event entries via the
    state's own logging API. It is a pure coordination layer, designed
    to make future extensions (parallel execution, voting, agent
    priorities, approval workflows, memory integration) easy to add
    without touching WorkflowState or the Orchestrator.
    """

    def __init__(self, state: WorkflowState) -> None:
        """
        Initialize the Boardroom with a shared WorkflowState.

        Args:
            state: The shared WorkflowState instance for this
                execution.

        Raises:
            BoardroomError: If state is None.
        """
        if state is None:
            raise BoardroomError("Boardroom cannot be initialized: WorkflowState is missing.")

        self._state: WorkflowState = state

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_state(self) -> WorkflowState:
        """
        Retrieve the underlying WorkflowState instance.

        Returns:
            The shared WorkflowState managed by this Boardroom.
        """
        return self._state

    def get_result(self, agent_name: str) -> Optional[Dict[str, object]]:
        """
        Retrieve the result produced by a specific agent.

        Args:
            agent_name: The human-readable agent name (e.g. "Finance",
                "Market", "Risk").

        Returns:
            The agent's structured result dictionary, or None if the
            agent has not yet completed.

        Raises:
            BoardroomError: If agent_name is not a recognized agent.
        """
        field_name = self._resolve_field(agent_name)
        return getattr(self._state, field_name)

    def has_completed(self, agent_name: str) -> bool:
        """
        Check whether a specific agent has produced a result.

        Args:
            agent_name: The human-readable agent name.

        Returns:
            True if the agent's result is present, False otherwise.

        Raises:
            BoardroomError: If agent_name is not a recognized agent.
        """
        return self.get_result(agent_name) is not None

    def list_completed_agents(self) -> List[str]:
        """
        List the names of all agents that have produced a result.

        Returns:
            A list of agent names, in pipeline order, whose results are
            currently populated in the WorkflowState.
        """
        return [
            name
            for name in AGENT_RESULT_FIELDS
            if self.has_completed(name)
        ]

    def list_pending_agents(self) -> List[str]:
        """
        List the names of all agents that have not yet produced a
        result.

        Returns:
            A list of agent names, in pipeline order, whose results are
            not yet populated in the WorkflowState.
        """
        return [
            name
            for name in AGENT_RESULT_FIELDS
            if not self.has_completed(name)
        ]

    def record_event(self, message: str) -> None:
        """
        Record a board-level event in the execution log.

        Args:
            message: Human-readable description of the event.

        Raises:
            BoardroomError: If message is empty.
        """
        if not message or not message.strip():
            raise BoardroomError("Boardroom cannot record an empty event.")

        self._state.add_log(f"[Boardroom] {message.strip()}")
        logger.info(message.strip())

    def get_execution_log(self) -> List[str]:
        """
        Retrieve the full execution log recorded so far.

        Returns:
            A list of timestamped, human-readable log entries.
        """
        return list(self._state.execution_log)

    def get_known_agents(self) -> List[str]:
        """
        List every agent name known to the Boardroom, regardless of
        completion status.

        Returns:
            A list of recognized agent names, in pipeline order.
        """
        return list(AGENT_RESULT_FIELDS.keys())

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_field(agent_name: str) -> str:
        """
        Resolve an agent name to its corresponding WorkflowState
        attribute name.

        Args:
            agent_name: The human-readable agent name.

        Returns:
            The WorkflowState attribute name that stores this agent's
            result.

        Raises:
            BoardroomError: If agent_name is not a recognized agent.
        """
        if agent_name not in AGENT_RESULT_FIELDS:
            raise BoardroomError(
                f"Boardroom: unknown agent name '{agent_name}'. "
                f"Known agents: {list(AGENT_RESULT_FIELDS.keys())}"
            )

        return AGENT_RESULT_FIELDS[agent_name]