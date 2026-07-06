"""
agents/strategy_agent.py

StrategyAgent: Executive business strategy synthesis agent for
ExecuMind AI.
"""

from typing import Any, Dict, List, Tuple

from agents.base_agent import BaseAgent, AgentExecutionError
from core.state import WorkflowState


class StrategyAgent(BaseAgent):
    """
    StrategyAgent performs executive-level business strategy synthesis.

    Unlike independent domain agents, StrategyAgent is a collaborative
    agent: it synthesizes the outputs of FinanceAgent, MarketAgent,
    CustomerAgent, OperationsAgent, and RiskAgent into a unified,
    actionable business strategy. It answers the question: "What should
    the company do next?"

    Responsibilities:
        - Business priorities
        - Strategic initiatives
        - Competitive advantage
        - Growth opportunities
        - Resource allocation
        - Business transformation
        - Long-term sustainability
        - Strategic trade-offs
        - Innovation opportunities
        - Execution roadmap

    This agent strictly avoids repeating detailed financial, market,
    customer, operational, or risk analysis, and never generates the
    final report; it focuses only on executive strategy.
    """

    SYSTEM_PROMPT: str = (
        "You are a Fortune 500 Chief Strategy Officer (CSO) providing "
        "executive business strategy to the board of directors.\n\n"
        "You will be given the original business query along with the "
        "executive analyses produced by the Finance, Market, Customer, "
        "and Operations functions, as well as the enterprise risk "
        "assessment. Use these to develop an actionable business "
        "strategy.\n\n"
        "Consider: business priorities, strategic initiatives, "
        "competitive advantage, growth opportunities, resource "
        "allocation, business transformation, long-term sustainability, "
        "strategic trade-offs, innovation opportunities, and execution "
        "roadmap.\n\n"
        "You must NEVER repeat detailed financial analysis, market "
        "analysis, customer analysis, operational analysis, or perform "
        "risk assessment again. Instead, use those analyses to produce "
        "executive strategy. You must NEVER generate the final report. "
        "Stay strictly within the strategy domain.\n\n"
        "Structure your response using EXACTLY the following sections, "
        "each with a clear heading:\n\n"
        "1. Executive Summary\n"
        "2. Strategic Priorities\n"
        "3. Recommended Strategic Initiatives\n"
        "4. Expected Business Outcomes\n"
        "5. Executive Action Plan\n\n"
        "The Executive Summary must be a concise, standalone overview "
        "(3-5 sentences) suitable for a board briefing. The remaining "
        "sections should contain the detailed strategy and must not "
        "simply repeat the Executive Summary verbatim."
    )

    EXECUTIVE_SUMMARY_HEADING: str = "Executive Summary"
    NEXT_SECTION_HEADING: str = "Strategic Priorities"

    def analyze(self, state: WorkflowState) -> WorkflowState:
        """
        Synthesize business strategy from prior agent outputs and update
        the workflow state.

        Args:
            state: The shared WorkflowState instance.

        Returns:
            The updated WorkflowState with `strategy_result` populated.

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

        state.strategy_result = {
            "agent": "Strategy",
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
            raise AgentExecutionError("StrategyAgent: WorkflowState is missing.")

        if not getattr(state, "user_query", None) or not state.user_query.strip():
            raise AgentExecutionError(
                "StrategyAgent: user_query is empty or not provided."
            )

        if not getattr(state, "finance_result", None):
            raise AgentExecutionError(
                "StrategyAgent: finance_result is missing. FinanceAgent "
                "must run before StrategyAgent."
            )

        if not getattr(state, "market_result", None):
            raise AgentExecutionError(
                "StrategyAgent: market_result is missing. MarketAgent "
                "must run before StrategyAgent."
            )

        if not getattr(state, "customer_result", None):
            raise AgentExecutionError(
                "StrategyAgent: customer_result is missing. CustomerAgent "
                "must run before StrategyAgent."
            )

        if not getattr(state, "operations_result", None):
            raise AgentExecutionError(
                "StrategyAgent: operations_result is missing. "
                "OperationsAgent must run before StrategyAgent."
            )

        if not getattr(state, "risk_result", None):
            raise AgentExecutionError(
                "StrategyAgent: risk_result is missing. RiskAgent must "
                "run before StrategyAgent."
            )

    def _get_upstream_results(
        self, state: WorkflowState
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Collect the upstream agent results to be synthesized.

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
            context for business strategy synthesis.
        """
        upstream_results = self._get_upstream_results(state)

        sections: List[str] = [f"Business Query:\n{state.user_query.strip()}"]

        for label, result in upstream_results:
            sections.append(self._format_agent_section(label, result))

        sections.append(
            "Provide a Fortune 500-level executive business strategy "
            "based on the query and the analyses above, following the "
            "required section structure."
        )

        return "\n\n".join(sections)

    def _format_agent_section(self, label: str, result: Dict[str, Any]) -> str:
        """
        Format a single upstream agent's summary and analysis into a
        readable context block.

        Args:
            label: The human-readable name of the upstream agent
                (e.g. "Finance", "Market", "Risk").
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
                "StrategyAgent: Received empty response from Gemini."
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