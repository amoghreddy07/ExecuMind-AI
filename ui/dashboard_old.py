"""
ui/dashboard.py

Executive dashboard presentation coordinator for ExecuMind AI.

This module assembles the reusable UI components (ui/components.py)
and chart functions (ui/charts.py) into one professional executive
dashboard. It contains no AI logic, no business analysis, and never
communicates with Gemini, agents, or the Orchestrator. It only
organizes and renders data already stored inside a WorkflowState.
"""

import logging
from typing import Any, Dict, Optional

import streamlit as st

from core.state import WorkflowState

from ui.components import (
    render_page_title,
    render_section_header,
    render_agent_result_card,
    render_execution_log,
    render_error_message,
    render_empty_state,
    render_divider,
)

from ui.charts import (
    render_kpi_metrics,
    render_agent_completion_chart,
    render_agent_confidence_chart,
    render_execution_timeline,
    render_risk_distribution_chart,
    render_summary_statistics,
)

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# Canonical, ordered list of agent labels and the WorkflowState
# attribute holding each agent's result. Kept local to this module so
# the dashboard stays decoupled from backend internals.
AGENT_RESULT_FIELDS: Dict[str, str] = {
    "Finance": "finance_result",
    "Market": "market_result",
    "Customer": "customer_result",
    "Operations": "operations_result",
    "Risk": "risk_result",
    "Strategy": "strategy_result",
    "Debate": "debate_result",
}


def render_dashboard(state: WorkflowState) -> None:
    """
    Render the complete executive dashboard for a given WorkflowState.

    Args:
        state: The WorkflowState containing all agent results,
            execution logs, and errors to display.
    """
    if state is None:
        render_error_message("No workflow state available to display.")
        return

    render_page_title(
        "ExecuMind AI — Executive Dashboard",
        caption="A consolidated view of the executive board's analysis.",
    )

    render_overview_section(state)
    render_divider()

    render_visualization_section(state)
    render_divider()

    render_agent_sections(state)
    render_divider()

    render_report_section(state)
    render_divider()

    render_execution_section(state)

    render_error_section(state)


def render_overview_section(state: WorkflowState) -> None:
    """
    Render the executive overview section, including the original
    business query and high-level KPI metrics.

    Args:
        state: The WorkflowState to summarize.
    """
    render_section_header("Executive Overview")

    st.markdown(f"**Business Query:** {state.user_query or 'N/A'}")

    render_kpi_metrics(state)


def render_visualization_section(state: WorkflowState) -> None:
    """
    Render the visualization section, including agent completion
    status, confidence scores, and risk distribution.

    Args:
        state: The WorkflowState containing agent results to visualize.
    """
    render_section_header("Executive Insights")

    col1, col2 = st.columns(2)

    with col1:
        render_section_header("Agent Completion Status", level="subheader")
        render_agent_completion_chart(state)

    with col2:
        render_section_header("Agent Confidence Scores", level="subheader")
        render_agent_confidence_chart(state)

    render_section_header("Risk Distribution", level="subheader")
    render_risk_distribution_chart(state.risk_result)

    render_section_header("Summary Statistics", level="subheader")
    render_summary_statistics(state)


def render_agent_sections(state: WorkflowState) -> None:
    """
    Render individual result cards for each domain and collaborative
    agent (Finance, Market, Customer, Operations, Risk, Strategy,
    Debate).

    Args:
        state: The WorkflowState containing each agent's result.
    """
    render_section_header("Individual Agent Results")

    for label, field_name in AGENT_RESULT_FIELDS.items():
        agent_result: Optional[Dict[str, Any]] = getattr(state, field_name, None)
        render_agent_result_card(agent_result)
        render_divider()


def render_report_section(state: WorkflowState) -> None:
    """
    Render the final consolidated executive report.

    Args:
        state: The WorkflowState containing the final report.
    """
    render_section_header("Final Executive Report")
    render_agent_result_card(state.final_report)


def render_execution_section(state: WorkflowState) -> None:
    """
    Render the execution timeline and full execution log.

    Args:
        state: The WorkflowState containing the execution log.
    """
    render_section_header("Execution Overview")

    render_section_header("Execution Timeline", level="subheader")
    render_execution_timeline(state.execution_log)

    render_execution_log(state.execution_log)


def render_error_section(state: WorkflowState) -> None:
    """
    Render any errors recorded on the WorkflowState, if present.

    Args:
        state: The WorkflowState to inspect for errors.
    """
    if not state.errors:
        return

    render_section_header("Errors")

    with st.expander("Errors", expanded=True):
        if not state.errors:
            render_empty_state("No errors recorded.")
            return

        for error in state.errors:
            render_error_message(error)