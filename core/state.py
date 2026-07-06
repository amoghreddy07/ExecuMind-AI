"""
core/state.py

Shared workflow state for the ExecuMind AI multi-agent platform.
Every agent reads from and writes back into a single WorkflowState
instance, which acts as the single source of truth for one execution
of the agent pipeline.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict


@dataclass
class WorkflowState:
    """
    Shared, mutable state object passed through the entire agent pipeline.

    A single WorkflowState instance is created per execution (per user
    query) and passed by reference to every agent (Finance, Market,
    Customer, Operations, Risk, Strategy, Debate, Report). Each agent
    reads whatever fields it needs and writes its own result back into
    the matching field.

    This class is a pure data container. It holds no AI logic, makes no
    Gemini calls, and performs no analysis.

    Attributes:
        user_query: The original query/request submitted by the user.
        conversation_id: Unique identifier for this workflow execution.
        timestamp: When this workflow execution was created.
        finance_result: Output produced by the Finance agent.
        market_result: Output produced by the Market agent.
        customer_result: Output produced by the Customer agent.
        operations_result: Output produced by the Operations agent.
        risk_result: Output produced by the Risk agent.
        strategy_result: Output produced by the Strategy agent.
        debate_result: Output produced by the Debate agent.
        final_report: Final consolidated report produced by the Report agent.
        metadata: Free-form key/value data about this execution
            (e.g. model used, config flags). Kept generic on purpose so
            new metadata can be added without changing this class.
        errors: List of error messages collected during execution.
        execution_log: List of human-readable log messages recorded
            during execution, in chronological order.
    """

    user_query: str = ""
    conversation_id: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)

    finance_result: Optional[Dict[str, object]] = None
    market_result: Optional[Dict[str, object]] = None
    customer_result: Optional[Dict[str, object]] = None
    operations_result: Optional[Dict[str, object]] = None
    risk_result: Optional[Dict[str, object]] = None
    strategy_result: Optional[Dict[str, object]] = None
    debate_result: Optional[Dict[str, object]] = None
    final_report: Optional[Dict[str, object]] = None

    metadata: Dict[str, object] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    execution_log: List[str] = field(default_factory=list)

    def add_log(self, message: str) -> None:
        """
        Append a timestamped message to the execution log.

        Args:
            message: Human-readable log message.
        """
        timestamp = datetime.utcnow().isoformat()
        self.execution_log.append(f"[{timestamp}] {message}")

    def add_error(self, error: str) -> None:
        """
        Record an error message encountered during workflow execution.

        Args:
            error: Human-readable error message.
        """
        timestamp = datetime.utcnow().isoformat()
        self.errors.append(f"[{timestamp}] {error}")

    def clear(self) -> None:
        """
        Reset all agent results, metadata, errors, and logs to their
        default empty state, while preserving user_query,
        conversation_id, and timestamp.
        """
        self.finance_result = None
        self.market_result = None
        self.customer_result = None
        self.operations_result = None
        self.risk_result = None
        self.strategy_result = None
        self.debate_result = None
        self.final_report = None

        self.metadata = {}
        self.errors = []
        self.execution_log = []

    def to_dict(self) -> Dict[str, object]:
        """
        Convert the workflow state into a plain dictionary, suitable for
        serialization or logging.

        Returns:
            A dictionary representation of the current state.
        """
        return {
            "user_query": self.user_query,
            "conversation_id": self.conversation_id,
            "timestamp": self.timestamp.isoformat(),
            "finance_result": self.finance_result,
            "market_result": self.market_result,
            "customer_result": self.customer_result,
            "operations_result": self.operations_result,
            "risk_result": self.risk_result,
            "strategy_result": self.strategy_result,
            "debate_result": self.debate_result,
            "final_report": self.final_report,
            "metadata": self.metadata,
            "errors": self.errors,
            "execution_log": self.execution_log,
        }