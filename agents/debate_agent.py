"""
agents/debate_agent.py

DebateAgent: Executive board review agent for ExecuMind AI.
"""

from typing import Any, Dict, List, Tuple

from agents.base_agent import BaseAgent, AgentExecutionError
from core.state import WorkflowState


class DebateAgent(BaseAgent):
    """
    DebateAgent performs an executive board-level critical review of the
    proposed business strategy.

    Unlike previous agents, DebateAgent does not perform new business
    analysis and does not create a new strategy. Instead, it acts as an
    Executive Board Review Committee that critically evaluates the
    strategy produced by StrategyAgent, challenging assumptions,
    identifying weaknesses, exposing blind spots, highlighting
    trade-offs, and suggesting alternative viewpoints before the
    strategy is approved.

    Responsibilities:
        - Challenge assumptions
        - Identify weaknesses
        - Identify hidden risks
        - Identify unrealistic expectations
        - Highlight execution challenges
        - Discuss strategic trade-offs
        - Suggest alternative viewpoints
        - Recommend improvements

    This agent strictly avoids rewriting the strategy and never
    generates the final report; it focuses only on critical board-level
    review.
    """

    SYSTEM_PROMPT: str = (
        "You are an Executive Board Review Committee consisting of "
        "experienced CEOs, CFOs, COOs, CROs, and independent board "
        "members.\n\n"
        "You will be given the original business query, the executive "
        "analyses produced by the Finance, Market, Customer, and "
        "Operations functions, the enterprise risk assessment, and the "
        "proposed business strategy. Your responsibility is NOT to "
        "create a new strategy.\n\n"
        "Instead, critically evaluate the proposed strategy. Challenge "
        "assumptions, identify weaknesses, identify hidden risks, "
        "identify unrealistic expectations, highlight execution "
        "challenges, discuss strategic trade-offs, suggest alternative "
        "viewpoints, and recommend improvements. Maintain an objective, "
        "constructive, executive tone.\n\n"
        "You must NEVER rewrite the strategy. You must NEVER generate "
        "the final report. Stay strictly within the critical review "
        "domain.\n\n"
        "Structure your response using EXACTLY the following sections, "
        "each with a clear heading:\n\n"
        "1. Executive Summary\n"
        "2. Strengths of the Proposed Strategy\n"
        "3. Weaknesses and Concerns\n"
        "4. Alternative Recommendations\n"
        "5. Final Board Opinion\n\n"
        "The Executive Summary must be a concise, standalone overview "
        "(3-5 sentences) suitable for a board briefing. The remaining "
        "sections should contain the detailed review and must not "
        "simply repeat the Executive Summary verbatim."
    )

    EXECUTIVE_SUMMARY_HEADING: str = "Executive Summary"
    NEXT_SECTION_HEADING: str = "Strengths of the Proposed Strategy"

    def analyze(self, state: WorkflowState) -> WorkflowState:
        """
        Critically review the proposed strategy from prior agent outputs
        and update the workflow state.

        Args:
            state: The shared WorkflowState instance.

        Returns:
            The updated WorkflowState with `debate_result` populated.

        Raises:
            AgentExecutionError: If validation fails or analysis cannot
                be completed.
        """
        self._validate_state(state)

        raw_response: str = self._ask_gemini(
            prompt=self._build_context(state),
            system_prompt=self.SYSTEM_PROMPT,
        )

        summary, analysis = self._parse_response(raw_response)

        state.debate_result = {
            "agent": "Debate",
            "status": "completed",
            "summary": summary,
            "analysis": analysis,
            "confidence": 0.90,
            "version": "1.0",
        }

        return state

    def _validate_state(self, state: WorkflowState) -> None:
        """
        Validate that the workflow state and all required upstream
        dependencies are present.

        Args:
            state: The shared WorkflowState instance.

        Raises:
            AgentExecutionError: If state is missing, user_query is
                empty, or any required upstream result is missing.
        """
        if state is None:
            raise AgentExecutionError("DebateAgent: WorkflowState is missing.")

        if not getattr(state, "user_query", None) or not state.user_query.strip():
            raise AgentExecutionError(
                "DebateAgent: user_query is empty or not provided."
            )

        if not getattr(state, "finance_result", None):
            raise AgentExecutionError(
                "DebateAgent: finance_result is missing. FinanceAgent "
                "must run before DebateAgent."
            )

        if not getattr(state, "market_result", None):
            raise AgentExecutionError(
                "DebateAgent: market_result is missing. MarketAgent "
                "must run before DebateAgent."
            )

        if not getattr(state, "customer_result", None):
            raise AgentExecutionError(
                "DebateAgent: customer_result is missing. CustomerAgent "
                "must run before DebateAgent."
            )

        if not getattr(state, "operations_result", None):
            raise AgentExecutionError(
                "DebateAgent: operations_result is missing. "
                "OperationsAgent must run before DebateAgent."
            )

        if not getattr(state, "risk_result", None):
            raise AgentExecutionError(
                "DebateAgent: risk_result is missing. RiskAgent must "
                "run before DebateAgent."
            )

        if not getattr(state, "strategy_result", None):
            raise AgentExecutionError(
                "DebateAgent: strategy_result is missing. StrategyAgent "
                "must run before DebateAgent."
            )

    def _get_upstream_results(
        self, state: WorkflowState
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Collect the upstream agent results to be reviewed.

        Adding a new upstream agent (e.g. LegalAgent, HRAgent, ESGAgent,
        SalesAgent) only requires appending a new (label, result) entry
        to this list.

        Args:
            state: The shared WorkflowState instance.

        Returns:
            A list of (agent_label, agent_result) tuples in the order
            they should appear in the synthesized context.
        """
        return [
            ("Finance", state.finance_result),
            ("Market", state.market_result),
            ("Customer", state.customer_result),
            ("Operations", state.operations_result),
            ("Risk", state.risk_result),
            ("Strategy", state.strategy_result),
        ]

    def _build_context(self, state: WorkflowState) -> str:
        """
        Combine the original query and upstream agent analyses into a
        single structured prompt for Gemini.

        Args:
            state: The shared WorkflowState instance containing the
                upstream agent results.

        Returns:
            A formatted prompt string providing full cross-functional
            context for the board's critical review.
        """
        upstream_results = self._get_upstream_results(state)

        sections: List[str] = [f"Business Query:\n{state.user_query.strip()}"]

        for label, result in upstream_results:
            sections.append(self._format_agent_section(label, result))

        sections.append(
            "As the Executive Board Review Committee, critically "
            "evaluate the proposed strategy above based on the query "
            "and all preceding analyses, following the required "
            "section structure."
        )

        return "\n\n".join(sections)

    def _format_agent_section(self, label: str, result: Dict[str, Any]) -> str:
        """
        Format a single upstream agent's summary and analysis into a
        readable context block.

        Args:
            label: The human-readable name of the upstream agent
                (e.g. "Finance", "Market", "Strategy").
            result: The structured result dictionary produced by the
                upstream agent.

        Returns:
            A formatted string containing the agent's summary and
            analysis sections.
        """
        summary: str = self._extract_field(result, "summary")
        analysis: str = self._extract_field(result, "analysis")

        return (
            f"{label} Summary:\n{summary}\n\n"
            f"{label} Analysis:\n{analysis}"
        )

    def _extract_field(self, result: Dict[str, Any], field: str) -> str:
        """
        Safely extract a named field from an upstream agent result.

        Args:
            result: The structured result dictionary produced by an
                upstream agent.
            field: The field name to extract (e.g. "summary",
                "analysis").

        Returns:
            The field's text if present, otherwise a fallback notice.
        """
        if not isinstance(result, dict):
            return "No data available."

        return result.get(field, "No data available.")

    def _parse_response(self, raw_response: str) -> Tuple[str, str]:
        """
        Separate the Executive Summary from the full detailed analysis.

        Args:
            raw_response: The full raw text returned by Gemini.

        Returns:
            A tuple of (summary, analysis) where `summary` is the
            extracted Executive Summary section and `analysis` is the
            complete response text.

        Raises:
            AgentExecutionError: If the raw response is empty.
        """
        if not raw_response or not raw_response.strip():
            raise AgentExecutionError(
                "DebateAgent: Received empty response from Gemini."
            )

        analysis: str = raw_response.strip()
        summary: str = self._extract_executive_summary(analysis)

        return summary, analysis

    def _extract_executive_summary(self, text: str) -> str:
        """
        Extract the Executive Summary section from the full response.

        Args:
            text: The complete analysis text.

        Returns:
            The extracted Executive Summary text, or a truncated
            fallback of the full text if the section cannot be located.
        """
        lower_text = text.lower()
        start_marker = self.EXECUTIVE_SUMMARY_HEADING.lower()
        end_marker = self.NEXT_SECTION_HEADING.lower()

        start_index = lower_text.find(start_marker)
        if start_index == -1:
            return self._fallback_summary(text)

        start_index += len(start_marker)
        end_index = lower_text.find(end_marker, start_index)

        if end_index == -1:
            extracted = text[start_index:]
        else:
            extracted = text[start_index:end_index]

        cleaned = extracted.strip(" \n:.-")

        return cleaned if cleaned else self._fallback_summary(text)

    def _fallback_summary(self, text: str, max_length: int = 400) -> str:
        """
        Produce a fallback summary when the Executive Summary section
        cannot be reliably extracted.

        Args:
            text: The complete analysis text.
            max_length: Maximum character length of the fallback summary.

        Returns:
            A truncated portion of the full text to use as a summary.
        """
        truncated = text.strip()[:max_length].rstrip()
        return truncated + ("..." if len(text.strip()) > max_length else "")