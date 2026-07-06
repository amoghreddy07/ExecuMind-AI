"""
core/orchestrator.py

Executive Orchestrator for ExecuMind AI.

Coordinates the sequential execution of all specialized agents, passing
a single shared WorkflowState through the entire pipeline. The
orchestrator does not perform any business analysis itself -- it only
decides which agent runs, in what order, and how failures are handled.
"""

import logging
from typing import List, Type

from core.state import WorkflowState
from agents.base_agent import BaseAgent, AgentExecutionError

from agents.finance_agent import FinanceAgent
from agents.market_agent import MarketAgent
from agents.customer_agent import CustomerAgent
from agents.operations_agent import OperationsAgent
from agents.risk_agent import RiskAgent
from agents.strategy_agent import StrategyAgent
from agents.debate_agent import DebateAgent
from agents.report_agent import ReportAgent


logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class OrchestratorError(Exception):
    """Raised when the workflow cannot continue due to an agent failure."""


AGENT_PIPELINE: List[Type[BaseAgent]] = [
    FinanceAgent,
    MarketAgent,
    CustomerAgent,
    OperationsAgent,
    RiskAgent,
    StrategyAgent,
    DebateAgent,
    ReportAgent,
]


class Orchestrator:
    """
    Coordinates sequential execution of every AI agent in the
    ExecuMind AI pipeline.

    The Orchestrator receives a single WorkflowState, runs each agent
    in a fixed order (Finance -> Market -> Customer -> Operations ->
    Risk -> Strategy -> Debate -> Report), and passes the SAME
    WorkflowState object to every agent so results accumulate in one
    place.

    The Orchestrator has no knowledge of how any agent works
    internally. It only knows how to run an agent and receive back an
    updated WorkflowState.

    This version executes agents strictly sequentially, with no async,
    threading, or parallelism, to keep the workflow deterministic and
    easy to debug.
    """

    def __init__(self) -> None:
        """Initialize the Orchestrator and its ordered agent pipeline."""
        self._agents: List[BaseAgent] = self._initialize_agents()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: WorkflowState) -> WorkflowState:
        """
        Execute the full agent pipeline against the given WorkflowState.

        Args:
            state: The shared WorkflowState to pass through every agent.

        Returns:
            The updated WorkflowState, after every agent has run
            successfully.

        Raises:
            OrchestratorError: If validation fails, or if any agent
                fails. The error and a log entry are recorded in the
                state before raising (when possible).
        """
        self._validate_state(state)

        self._log_step(state, "Orchestrator started")

        for agent in self._agents:
            state = self._execute_agent(agent, state)

        self._log_step(state, "Orchestrator finished")
        return state

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _initialize_agents() -> List[BaseAgent]:
        """
        Instantiate every agent defined in AGENT_PIPELINE, in order.

        Returns:
            An ordered list of BaseAgent instances representing the
            full pipeline.
        """
        return [agent_cls() for agent_cls in AGENT_PIPELINE]

    @staticmethod
    def _validate_state(state: WorkflowState) -> None:
        """
        Validate the WorkflowState before starting the pipeline.

        Args:
            state: The WorkflowState to validate.

        Raises:
            OrchestratorError: If state is None or user_query is empty.
        """
        if state is None:
            message = "Orchestrator cannot run: WorkflowState is None"
            logger.error(message)
            raise OrchestratorError(message)

        if not state.user_query or not state.user_query.strip():
            message = "Orchestrator cannot run: user_query is empty"
            state.add_error(message)
            logger.error(message)
            raise OrchestratorError(message)

    def _execute_agent(
        self, agent: BaseAgent, state: WorkflowState
    ) -> WorkflowState:
        """
        Run a single agent against the shared state, handling logging
        and errors.

        Args:
            agent: The agent instance to execute.
            state: The shared WorkflowState.

        Returns:
            The updated WorkflowState returned by the agent.

        Raises:
            OrchestratorError: If the agent raises any exception.
        """
        self._log_step(state, f"{agent.agent_name} started")

        try:
            state = agent.run(state)
        except AgentExecutionError as exc:
            self._fail(state, agent, exc)
        except Exception as exc:
            self._fail(state, agent, exc)

        self._log_step(state, f"{agent.agent_name} finished")
        return state

    def _fail(
        self, state: WorkflowState, agent: BaseAgent, error: Exception
    ) -> None:
        """
        Record a critical agent failure in the state and stop the
        workflow by raising OrchestratorError.

        Args:
            state: The shared WorkflowState.
            agent: The agent that failed.
            error: The exception raised by the agent.

        Raises:
            OrchestratorError: Always raised to halt execution.
        """
        message = f"{agent.agent_name} failed: {error}"
        state.add_error(message)
        self._log_step(state, f"Orchestrator stopped | reason={message}")
        logger.error(message)
        raise OrchestratorError(message) from error

    @staticmethod
    def _log_step(state: WorkflowState, message: str) -> None:
        """
        Record a log message in both the WorkflowState execution log
        and the module logger.

        Args:
            state: The shared WorkflowState.
            message: The message to log.
        """
        state.add_log(message)
        logger.info(message)