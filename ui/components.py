"""
ui/components.py

Reusable Streamlit UI components for ExecuMind AI.

This module contains only presentation logic. It performs no AI
processing, no business analysis, and never communicates with Gemini,
agents, or the Orchestrator. Each function renders one specific UI
element and can be composed freely across app.py, dashboard.py, or any
future Streamlit surface.
"""

import logging
from typing import Any, Dict, List, Optional

import streamlit as st

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def render_page_title(title: str, caption: Optional[str] = None) -> None:
    """
    Render the main page title with an optional caption.

    Args:
        title: The main title text.
        caption: Optional short description shown beneath the title.
    """
    st.title(title)

    if caption:
        st.caption(caption)


def render_section_header(
    label: str, subtitle: Optional[str] = None, level: str = "header"
) -> None:
    """
    Render a section header, with an optional subtitle.

    Args:
        label: The section heading text.
        subtitle: Optional short subtitle displayed beneath the header.
        level: The heading level to use, either "header" or
            "subheader". Defaults to "header".
    """
    if level == "subheader":
        st.subheader(label)
    else:
        st.header(label)

    if subtitle:
        st.markdown(f"*{subtitle}*")


def render_summary_card(agent_name: str, summary: str) -> None:
    """
    Render an executive summary card for a given agent.

    Args:
        agent_name: The human-readable agent name (e.g. "Finance").
        summary: The executive summary text to display.
    """
    st.markdown(f"**{agent_name} — Executive Summary**")
    st.info(summary or "No summary available.")


def render_analysis_card(agent_name: str, analysis: str) -> None:
    """
    Render a detailed analysis card for a given agent, inside an
    expandable section to keep the page compact.

    Args:
        agent_name: The human-readable agent name (e.g. "Finance").
        analysis: The full analysis text to display.
    """
    with st.expander(f"{agent_name} — Full Analysis"):
        st.write(analysis or "No detailed analysis available.")


def render_metric_card(
    label: str, value: Any, delta: Optional[Any] = None
) -> None:
    """
    Render a single metric using Streamlit's metric widget.

    Args:
        label: The metric's display label.
        value: The metric's current value.
        delta: Optional delta value shown alongside the metric.
    """
    st.metric(label=label, value=value, delta=delta)


def render_status_badge(status: str) -> None:
    """
    Render a small status indicator for an agent or workflow state.

    Args:
        status: The status string (e.g. "completed", "pending",
            "failed"). Matching is case-insensitive.
    """
    normalized_status = (status or "").strip().lower()

    if normalized_status == "completed":
        st.success(f"Status: {status}")
    elif normalized_status == "pending":
        st.warning(f"Status: {status}")
    elif normalized_status == "failed":
        st.error(f"Status: {status}")
    else:
        st.info(f"Status: {status}")


def render_error_message(message: str) -> None:
    """
    Render an error message in a consistent, prominent style.

    Args:
        message: The error text to display.
    """
    st.error(message)


def render_success_message(message: str) -> None:
    """
    Render a success message in a consistent style.

    Args:
        message: The success text to display.
    """
    st.success(message)


def render_info_message(message: str) -> None:
    """
    Render an informational message in a consistent style.

    Args:
        message: The informational text to display.
    """
    st.info(message)


def render_execution_log(log_entries: List[str], expanded: bool = False) -> None:
    """
    Render a list of execution log entries inside an expandable
    section.

    Args:
        log_entries: A list of human-readable, timestamped log
            messages.
        expanded: Whether the expander should be open by default.
            Defaults to False.
    """
    with st.expander("Execution Log", expanded=expanded):
        if not log_entries:
            render_empty_state("No execution log entries recorded.")
            return

        for entry in log_entries:
            st.text(entry)


def render_empty_state(message: str = "Nothing to display yet.") -> None:
    """
    Render a neutral placeholder message for empty or not-yet-populated
    sections.

    Args:
        message: The placeholder text to display.
    """
    st.markdown(f"_{message}_")


def render_agent_result_card(agent_result: Optional[Dict[str, Any]]) -> None:
    """
    Render a complete card for a single agent's structured result,
    combining its status badge, summary, and full analysis.

    Args:
        agent_result: The structured result dictionary produced by an
            agent (containing "agent", "status", "summary", and
            "analysis" keys), or None if the agent has not yet
            completed.
    """
    if not agent_result:
        render_empty_state("This agent has not completed yet.")
        return

    agent_name = agent_result.get("agent", "Unknown Agent")
    status = agent_result.get("status", "unknown")
    summary = agent_result.get("summary", "")
    analysis = agent_result.get("analysis", "")

    render_section_header(agent_name, level="subheader")
    render_status_badge(status)
    render_summary_card(agent_name, summary)
    render_analysis_card(agent_name, analysis)


def render_divider() -> None:
    """
    Render a simple horizontal divider between UI sections.
    """
    st.markdown("---")