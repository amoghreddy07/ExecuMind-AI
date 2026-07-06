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
from typing import Any, Dict, List, Optional, Tuple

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
    render_status_badge,
    render_summary_card,
    render_analysis_card,
    render_info_message,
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

# Ordered tab definitions for the executive report section.
# Each entry maps a tab label to its corresponding WorkflowState
# attribute name.
REPORT_TAB_FIELDS: List[Tuple[str, str]] = [
    ("📋 Executive Summary", "final_report"),
    ("💰 Finance", "finance_result"),
    ("📊 Market", "market_result"),
    ("👥 Customer", "customer_result"),
    ("⚙️ Operations", "operations_result"),
    ("⚠️ Risk", "risk_result"),
    ("🎯 Strategy", "strategy_result"),
    ("🗣️ Debate", "debate_result"),
    ("📄 Final Report", "final_report"),
]


# ---------------------------------------------------------------------------
# Private helper methods — presentation logic only
# ---------------------------------------------------------------------------


def _collect_agent_results(
    state: WorkflowState,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Collect all agent results from a WorkflowState into a simple
    dictionary keyed by agent label.

    Args:
        state: The WorkflowState to read agent results from.

    Returns:
        A dictionary mapping agent label to its result dictionary, or
        None if that agent has not yet completed.
    """
    return {
        label: getattr(state, field_name, None)
        for label, field_name in AGENT_RESULT_FIELDS.items()
    }


def _extract_recommendation(state: WorkflowState) -> str:
    """
    Extract the top-level executive recommendation from the
    WorkflowState, preferring the final report summary and falling
    back to the debate result.

    Args:
        state: The WorkflowState to read.

    Returns:
        A recommendation string, or a default placeholder.
    """
    if state.final_report and isinstance(state.final_report, dict):
        summary = state.final_report.get("summary", "")
        if summary:
            return summary

    if state.debate_result and isinstance(state.debate_result, dict):
        summary = state.debate_result.get("summary", "")
        if summary:
            return summary

    return "Awaiting executive board recommendation."


def _extract_confidence(state: WorkflowState) -> Optional[float]:
    """
    Extract the overall confidence score from the WorkflowState,
    preferring the final report and falling back to the average
    across completed agents.

    Args:
        state: The WorkflowState to read.

    Returns:
        A confidence float between 0 and 1, or None if unavailable.
    """
    if state.final_report and isinstance(state.final_report, dict):
        confidence = state.final_report.get("confidence")
        if confidence is not None:
            return float(confidence)

    results = _collect_agent_results(state)
    confidences = [
        result.get("confidence")
        for result in results.values()
        if isinstance(result, dict) and result.get("confidence") is not None
    ]

    if confidences:
        return sum(confidences) / len(confidences)

    return None


def _determine_execution_status(state: WorkflowState) -> str:
    """
    Determine the overall execution status label from the
    WorkflowState.

    Args:
        state: The WorkflowState to evaluate.

    Returns:
        One of "Completed", "In Progress", "Pending", or
        "Errors Detected".
    """
    results = _collect_agent_results(state)
    total = len(results)
    completed = sum(1 for r in results.values() if r is not None)

    if state.errors:
        return "Errors Detected"
    if completed == total and state.final_report is not None:
        return "Completed"
    if completed > 0:
        return "In Progress"

    return "Pending"


def _extract_overall_risk(state: WorkflowState) -> str:
    """
    Extract a human-readable overall risk level from the risk agent
    result.

    Args:
        state: The WorkflowState to read.

    Returns:
        A risk level string (e.g. "High", "Medium", "Low"), or "N/A".
    """
    if not state.risk_result or not isinstance(state.risk_result, dict):
        return "N/A"

    status = state.risk_result.get("status", "")
    if status:
        normalized = status.strip().lower()
        if "high" in normalized:
            return "🔴 High"
        if "medium" in normalized or "moderate" in normalized:
            return "🟡 Medium"
        if "low" in normalized:
            return "🟢 Low"

    confidence = state.risk_result.get("confidence")
    if confidence is not None:
        if confidence >= 0.8:
            return "🟢 Low"
        if confidence >= 0.5:
            return "🟡 Medium"
        return "🔴 High"

    return "N/A"


def _confidence_to_color(confidence: Optional[float]) -> str:
    """
    Map a confidence value to a hex color for the decision banner.

    Args:
        confidence: A float between 0 and 1, or None.

    Returns:
        A hex color string.
    """
    if confidence is None:
        return "#6B7280"

    if confidence >= 0.8:
        return "#059669"
    if confidence >= 0.6:
        return "#2563EB"
    if confidence >= 0.4:
        return "#D97706"

    return "#DC2626"


def _execution_status_color(status: str) -> str:
    """
    Map an execution status label to a hex color.

    Args:
        status: The status string.

    Returns:
        A hex color string.
    """
    normalized = status.strip().lower()

    if "completed" in normalized:
        return "#059669"
    if "progress" in normalized:
        return "#2563EB"
    if "error" in normalized:
        return "#DC2626"

    return "#6B7280"


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------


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

    render_decision_banner(state)
    render_divider()

    render_kpi_section(state)
    render_divider()

    render_charts_section(state)
    render_divider()

    render_report_tabs(state)
    render_divider()

    render_execution_section(state)

    render_error_section(state)


def render_decision_banner(state: WorkflowState) -> None:
    """
    Render a large, colored executive decision banner displaying the
    top-level recommendation, confidence score, and execution status.

    Args:
        state: The WorkflowState to summarize in the banner.
    """
    recommendation = _extract_recommendation(state)
    confidence = _extract_confidence(state)
    status = _determine_execution_status(state)

    bg_color = _confidence_to_color(confidence)
    status_color = _execution_status_color(status)

    confidence_display = f"{confidence:.0%}" if confidence is not None else "N/A"

    banner_html = f"""
    <div style="
        background: linear-gradient(135deg, {bg_color}22 0%, {bg_color}11 100%);
        border-left: 6px solid {bg_color};
        border-radius: 8px;
        padding: 28px 32px;
        margin-bottom: 8px;
    ">
        <div style="font-size: 13px; color: #6B7280; text-transform: uppercase;
                     letter-spacing: 1.5px; margin-bottom: 6px;">
            🏛️ Executive Decision
        </div>
        <div style="font-size: 18px; color: #111827; line-height: 1.6;
                     margin-bottom: 18px; max-width: 960px;">
            {recommendation}
        </div>
        <div style="display: flex; gap: 40px; flex-wrap: wrap;">
            <div>
                <span style="font-size: 11px; color: #6B7280;
                             text-transform: uppercase; letter-spacing: 1px;">
                    Confidence
                </span><br>
                <span style="font-size: 26px; font-weight: 700; color: {bg_color};">
                    {confidence_display}
                </span>
            </div>
            <div>
                <span style="font-size: 11px; color: #6B7280;
                             text-transform: uppercase; letter-spacing: 1px;">
                    Status
                </span><br>
                <span style="font-size: 26px; font-weight: 700; color: {status_color};">
                    {status}
                </span>
            </div>
        </div>
    </div>
    """

    st.markdown(banner_html, unsafe_allow_html=True)

    if state.user_query:
        st.caption(f"📌 Business Query: {state.user_query}")


def render_kpi_section(state: WorkflowState) -> None:
    """
    Render a row of four KPI metric cards summarizing pipeline
    progress, confidence, risk, and execution status.

    Args:
        state: The WorkflowState to summarize.
    """
    render_section_header("Key Performance Indicators")

    results = _collect_agent_results(state)
    total_agents = len(results)
    completed_agents = sum(1 for r in results.values() if r is not None)

    confidences = [
        r.get("confidence")
        for r in results.values()
        if isinstance(r, dict) and r.get("confidence") is not None
    ]
    average_confidence = (
        sum(confidences) / len(confidences) if confidences else None
    )

    overall_risk = _extract_overall_risk(state)
    execution_status = _determine_execution_status(state)

    confidence_display = (
        f"{average_confidence:.0%}" if average_confidence is not None else "N/A"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="✅ Completed Agents",
            value=f"{completed_agents}/{total_agents}",
        )

    with col2:
        st.metric(
            label="📈 Average Confidence",
            value=confidence_display,
        )

    with col3:
        st.metric(
            label="🛡️ Overall Risk",
            value=overall_risk,
        )

    with col4:
        st.metric(
            label="🔄 Execution Status",
            value=execution_status,
        )


def render_charts_section(state: WorkflowState) -> None:
    """
    Render the executive charts section in a 2×2 grid layout,
    including agent completion, confidence, risk distribution,
    and summary statistics.

    Args:
        state: The WorkflowState containing agent results to visualize.
    """
    render_section_header("Executive Insights")

    col1, col2 = st.columns(2)

    with col1:
        with st.container():
            render_section_header("Agent Completion Status", level="subheader")
            render_agent_completion_chart(state)

    with col2:
        with st.container():
            render_section_header("Agent Confidence Scores", level="subheader")
            render_agent_confidence_chart(state)

    col3, col4 = st.columns(2)

    with col3:
        with st.container():
            render_section_header("Risk Distribution", level="subheader")
            render_risk_distribution_chart(state.risk_result)

    with col4:
        with st.container():
            render_section_header("Summary Statistics", level="subheader")
            render_summary_statistics(state)


def render_report_tabs(state: WorkflowState) -> None:
    """
    Render the executive report inside a tabbed interface, with one
    tab per domain agent plus dedicated tabs for the executive
    summary and the final report.

    Args:
        state: The WorkflowState containing each agent's result.
    """
    render_section_header("Executive Report")

    tab_labels = [label for label, _ in REPORT_TAB_FIELDS]
    tabs = st.tabs(tab_labels)

    for tab, (label, field_name) in zip(tabs, REPORT_TAB_FIELDS):
        with tab:
            agent_result: Optional[Dict[str, Any]] = getattr(
                state, field_name, None
            )

            if label.startswith("📋"):
                _render_executive_summary_tab(agent_result)
            elif label.startswith("📄"):
                _render_final_report_tab(agent_result)
            else:
                render_agent_result_card(agent_result)


def _render_executive_summary_tab(
    agent_result: Optional[Dict[str, Any]],
) -> None:
    """
    Render the Executive Summary tab, displaying only the top-level
    summary and status without the full analysis.

    Args:
        agent_result: The final_report result dictionary, or None.
    """
    if not agent_result or not isinstance(agent_result, dict):
        render_empty_state("Executive summary is not yet available.")
        return

    agent_name = agent_result.get("agent", "Executive Board")
    status = agent_result.get("status", "unknown")
    summary = agent_result.get("summary", "")
    confidence = agent_result.get("confidence")

    render_section_header(agent_name, level="subheader")
    render_status_badge(status)

    if confidence is not None:
        st.metric(
            label="Board Confidence",
            value=f"{float(confidence):.0%}",
        )

    st.markdown("")
    if summary:
        st.markdown("**Executive Summary**")
        render_info_message(summary)
    else:
        render_empty_state("No executive summary available.")


def _render_final_report_tab(
    agent_result: Optional[Dict[str, Any]],
) -> None:
    """
    Render the Final Report tab, displaying the complete consolidated
    analysis produced by the Report agent.

    Args:
        agent_result: The final_report result dictionary, or None.
    """
    if not agent_result or not isinstance(agent_result, dict):
        render_empty_state("Final report is not yet available.")
        return

    agent_name = agent_result.get("agent", "Final Report")
    status = agent_result.get("status", "unknown")
    summary = agent_result.get("summary", "")
    analysis = agent_result.get("analysis", "")

    render_section_header(agent_name, level="subheader")
    render_status_badge(status)

    if summary:
        render_summary_card(agent_name, summary)

    with st.expander("📑 Full Consolidated Report", expanded=False):
        st.write(analysis or "No detailed report available.")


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

    with st.container():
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

    with st.expander("⚠️ Errors", expanded=True):
        if not state.errors:
            render_empty_state("No errors recorded.")
            return

        for error in state.errors:
            render_error_message(error)