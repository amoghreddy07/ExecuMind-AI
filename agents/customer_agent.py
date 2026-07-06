"""
agents/customer_agent.py

CustomerAgent: Executive customer experience agent for ExecuMind AI.
"""

from typing import Tuple

from agents.base_agent import BaseAgent, AgentExecutionError
from core.state import WorkflowState


class CustomerAgent(BaseAgent):
    """
    CustomerAgent performs executive-level customer experience analysis
    only.

    Responsibilities:
        - Customer satisfaction
        - Customer behavior
        - Customer feedback
        - Customer pain points
        - Customer retention
        - Customer loyalty
        - Customer expectations
        - Customer journey
        - Brand perception
        - Customer engagement

    This agent strictly avoids finance, market, operations, risk, and
    strategy analysis, and never generates final reports or decisions.
    """

    SYSTEM_PROMPT: str = (
        "You are a Fortune 500 Chief Customer Experience Officer (CXO) "
        "providing executive customer analysis to the board of "
        "directors.\n\n"
        "Analyze the given business query strictly from a customer "
        "experience perspective, covering: customer satisfaction, "
        "customer behavior, customer feedback, customer pain points, "
        "customer retention, customer loyalty, customer expectations, "
        "customer journey, brand perception, and customer engagement.\n\n"
        "You must NEVER discuss finance, market, operations, risk, or "
        "strategy. Stay strictly within the customer experience domain.\n\n"
        "Structure your response using EXACTLY the following sections, "
        "each with a clear heading:\n\n"
        "1. Executive Summary\n"
        "2. Key Customer Insights\n"
        "3. Customer Risks\n"
        "4. Customer Experience Assessment\n"
        "5. Recommended Customer Actions\n\n"
        "The Executive Summary must be a concise, standalone overview "
        "(3-5 sentences) suitable for a board briefing. The remaining "
        "sections should contain the detailed analysis and must not "
        "simply repeat the Executive Summary verbatim."
    )

    EXECUTIVE_SUMMARY_HEADING: str = "Executive Summary"
    NEXT_SECTION_HEADING: str = "Key Customer Insights"

    def analyze(self, state: WorkflowState) -> WorkflowState:
        """
        Perform executive customer analysis and update the workflow state.

        Args:
            state: The shared WorkflowState instance.

        Returns:
            The updated WorkflowState with `customer_result` populated.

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

        state.customer_result = {
            "agent": "Customer",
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
            raise AgentExecutionError("CustomerAgent: WorkflowState is missing.")

        if not getattr(state, "user_query", None) or not state.user_query.strip():
            raise AgentExecutionError(
                "CustomerAgent: user_query is empty or not provided."
            )

    def _build_prompt(self, user_query: str) -> str:
        """
        Build the analysis prompt sent to Gemini.

        Args:
            user_query: The original business query from the user.

        Returns:
            A formatted prompt string requesting customer analysis.
        """
        return (
            f"Business Query:\n{user_query.strip()}\n\n"
            "Provide a Fortune 500-level executive customer experience "
            "analysis based on this query, following the required "
            "section structure."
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
                "CustomerAgent: Received empty response from Gemini."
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