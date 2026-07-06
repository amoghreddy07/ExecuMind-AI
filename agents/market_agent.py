"""
agents/market_agent.py

MarketAgent: Executive market intelligence agent for ExecuMind AI.
"""

from typing import Tuple

from agents.base_agent import BaseAgent, AgentExecutionError
from core.state import WorkflowState


class MarketAgent(BaseAgent):
    """
    MarketAgent performs executive-level market intelligence analysis only.

    Responsibilities:
        - Market trends
        - Industry growth
        - Industry landscape
        - Competitor analysis
        - Market opportunities
        - Market threats
        - Consumer demand
        - Competitive positioning
        - Emerging market shifts

    This agent strictly avoids finance, customer, operations, risk, and
    strategy analysis, and never generates final reports or decisions.
    """

    SYSTEM_PROMPT: str = (
        "You are a Fortune 500 Chief Market Intelligence Officer providing "
        "executive market analysis to the board of directors.\n\n"
        "Analyze the given business query strictly from a market "
        "intelligence perspective, covering: market trends, industry "
        "growth, industry landscape, competitor analysis, market "
        "opportunities, market threats, consumer demand, competitive "
        "positioning, and emerging market shifts.\n\n"
        "You must NEVER discuss finance, customers, operations, risk, or "
        "strategy. Stay strictly within the market intelligence domain.\n\n"
        "Structure your response using EXACTLY the following sections, "
        "each with a clear heading:\n\n"
        "1. Executive Summary\n"
        "2. Key Market Findings\n"
        "3. Market Risks\n"
        "4. Competitive Assessment\n"
        "5. Recommended Market Actions\n\n"
        "The Executive Summary must be a concise, standalone overview "
        "(3-5 sentences) suitable for a board briefing. The remaining "
        "sections should contain the detailed analysis and must not "
        "simply repeat the Executive Summary verbatim."
    )

    EXECUTIVE_SUMMARY_HEADING: str = "Executive Summary"
    NEXT_SECTION_HEADING: str = "Key Market Findings"

    def analyze(self, state: WorkflowState) -> WorkflowState:
        """
        Perform executive market analysis and update the workflow state.

        Args:
            state: The shared WorkflowState instance.

        Returns:
            The updated WorkflowState with `market_result` populated.

        Raises:
            AgentExecutionError: If validation fails or analysis cannot
                be completed.
        """
        self._validate_state(state)

        raw_response: str = self._ask_gemini(
            prompt=self._build_prompt(state.user_query),
            system_prompt=self.SYSTEM_PROMPT,
        )

        summary, analysis = self._parse_response(raw_response)

        state.market_result = {
            "agent": "Market",
            "status": "completed",
            "summary": summary,
            "analysis": analysis,
            "confidence": 0.90,
            "version": "1.0",
        }

        return state

    def _validate_state(self, state: WorkflowState) -> None:
        """
        Validate that the workflow state and user query are usable.

        Args:
            state: The shared WorkflowState instance.

        Raises:
            AgentExecutionError: If state is missing or user_query is
                empty.
        """
        if state is None:
            raise AgentExecutionError("MarketAgent: WorkflowState is missing.")

        if not getattr(state, "user_query", None) or not state.user_query.strip():
            raise AgentExecutionError(
                "MarketAgent: user_query is empty or not provided."
            )

    def _build_prompt(self, user_query: str) -> str:
        """
        Build the analysis prompt sent to Gemini.

        Args:
            user_query: The original business query from the user.

        Returns:
            A formatted prompt string requesting market analysis.
        """
        return (
            f"Business Query:\n{user_query.strip()}\n\n"
            "Provide a Fortune 500-level executive market analysis "
            "based on this query, following the required section "
            "structure."
        )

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
                "MarketAgent: Received empty response from Gemini."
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