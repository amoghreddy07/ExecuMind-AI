"""
agents/report_agent.py

ReportAgent: Executive board report generator for ExecuMind AI.
"""

from typing import Any, Dict, List, Tuple

from agents.base_agent import BaseAgent, AgentExecutionError
from core.state import WorkflowState


class ReportAgent(BaseAgent):
    """
    ReportAgent performs no new analysis and instead compiles the
    outputs of all previous agents into one polished executive report
    suitable for senior leadership.

    Unlike previous agents, ReportAgent must not perform financial,
    market, customer, or operations analysis, must not perform risk
    analysis, must not generate a new strategy, and must not critique
    the strategy. Its sole responsibility is compilation and
    presentation.

    Responsibilities:
        - Compile all previous executive outputs into one report
        - Maintain a formal executive writing style
        - Ensure the report flows naturally from section to section
        - Present conclusions objectively

    This agent strictly avoids generating new insights of any kind; it
    focuses only on producing the final executive board report.
    """

    SYSTEM_PROMPT: str = (
        "You are the Executive Board Report Generator.\n\n"
        "Your responsibility is NOT to generate new insights. Do NOT "
        "perform financial analysis, market analysis, customer "
        "analysis, operations analysis, or risk analysis. Do NOT "
        "generate a new strategy. Do NOT critique the strategy.\n\n"
        "Instead, compile all previous executive outputs into one "
        "professional, well-structured executive report. Maintain a "
        "formal executive writing style. Ensure the report flows "
        "naturally from one section to the next. Present conclusions "
        "objectively.\n\n"
        "Structure your response using EXACTLY the following sections, "
        "each with a clear heading:\n\n"
        "1. Executive Summary\n"
        "2. Financial Overview\n"
        "3. Market Overview\n"
        "4. Customer Overview\n"
        "5. Operations Overview\n"
        "6. Enterprise Risk Summary\n"
        "7. Strategic Recommendations\n"
        "8. Executive Board Review\n"
        "9. Final Executive Recommendation\n\n"
        "The Executive Summary must be a concise, standalone overview "
        "(3-5 sentences) suitable for a board briefing. The remaining "
        "sections should compile the detailed content and must not "
        "simply repeat the Executive Summary verbatim."
    )

    EXECUTIVE_SUMMARY_HEADING: str = "Executive Summary"
    NEXT_SECTION_HEADING: str = "Financial Overview"

    def analyze(self, state: WorkflowState) -> WorkflowState:
        """
        Compile the final executive report from all prior agent outputs
        and update the workflow state.

        Args:
            state: The shared WorkflowState instance.

        Returns:
            The updated WorkflowState with `final_report` populated.

        Raises:
            AgentExecutionError: If validation fails or the report
                cannot be generated.
        """
        self._validate_state(state)

        raw_response: str = self._ask_gemini(
            prompt=self._build_context(state),
            system_prompt=self.SYSTEM_PROMPT,
        )

        summary, analysis = self._parse_response(raw_response)

        state.final_report = {
            "agent": "Report",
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
            raise AgentExecutionError("ReportAgent: WorkflowState is missing.")

        if not getattr(state, "user_query", None) or not state.user_query.strip():
            raise AgentExecutionError(
                "ReportAgent: user_query is empty or not provided."
            )

        if not getattr(state, "finance_result", None):
            raise AgentExecutionError(
                "ReportAgent: finance_result is missing. FinanceAgent "
                "must run before ReportAgent."
            )

        if not getattr(state, "market_result", None):
            raise AgentExecutionError(
                "ReportAgent: market_result is missing. MarketAgent "
                "must run before ReportAgent."
            )

        if not getattr(state, "customer_result", None):
            raise AgentExecutionError(
                "ReportAgent: customer_result is missing. CustomerAgent "
                "must run before ReportAgent."
            )

        if not getattr(state, "operations_result", None):
            raise AgentExecutionError(
                "ReportAgent: operations_result is missing. "
                "OperationsAgent must run before ReportAgent."
            )

        if not getattr(state, "risk_result", None):
            raise AgentExecutionError(
                "ReportAgent: risk_result is missing. RiskAgent must "
                "run before ReportAgent."
            )

        if not getattr(state, "strategy_result", None):
            raise AgentExecutionError(
                "ReportAgent: strategy_result is missing. StrategyAgent "
                "must run before ReportAgent."
            )

        if not getattr(state, "debate_result", None):
            raise AgentExecutionError(
                "ReportAgent: debate_result is missing. DebateAgent "
                "must run before ReportAgent."
            )

    def _get_upstream_results(
        self, state: WorkflowState
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Collect the upstream agent results to be compiled.

        Adding a new upstream agent (e.g. LegalAgent, HRAgent, ESGAgent,
        SalesAgent) only requires appending a new (label, result) entry
        to this list.

        Args:
            state: The shared WorkflowState instance.

        Returns:
            A list of (agent_label, agent_result) tuples in the order
            they should appear in the compiled context.
        """
        return [
            ("Finance", state.finance_result),
            ("Market", state.market_result),
            ("Customer", state.customer_result),
            ("Operations", state.operations_result),
            ("Risk", state.risk_result),
            ("Strategy", state.strategy_result),
            ("Debate", state.debate_result),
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
            context for compiling the final executive report.
        """
        upstream_results = self._get_upstream_results(state)

        sections: List[str] = [f"Business Query:\n{state.user_query.strip()}"]

        for label, result in upstream_results:
            sections.append(self._format_agent_section(label, result))

        sections.append(
            "Compile the executive outputs above into one polished, "
            "board-ready executive report, following the required "
            "section structure."
        )

        return "\n\n".join(sections)

    def _format_agent_section(self, label: str, result: Dict[str, Any]) -> str:
        """
        Format a single upstream agent's summary and analysis into a
        readable context block.

        Args:
            label: The human-readable name of the upstream agent
                (e.g. "Finance", "Market", "Debate").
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
        Separate the Executive Summary from the full detailed report.

        Args:
            raw_response: The full raw text returned by Gemini.

        Returns:
            A tuple of (summary, analysis) where `summary` is the
            extracted Executive Summary section and `analysis` is the
            complete report text.

        Raises:
            AgentExecutionError: If the raw response is empty.
        """
        if not raw_response or not raw_response.strip():
            raise AgentExecutionError(
                "ReportAgent: Received empty response from Gemini."
            )

        analysis: str = raw_response.strip()
        summary: str = self._extract_executive_summary(analysis)

        return summary, analysis

    def _extract_executive_summary(self, text: str) -> str:
        """
        Extract the Executive Summary section from the full report.

        Args:
            text: The complete report text.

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
            text: The complete report text.
            max_length: Maximum character length of the fallback summary.

        Returns:
            A truncated portion of the full text to use as a summary.
        """
        truncated = text.strip()[:max_length].rstrip()
        return truncated + ("..." if len(text.strip()) > max_length else "")