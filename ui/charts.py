"""
ui/charts.py

Reusable chart and visualization components for ExecuMind AI.

This module is responsible ONLY for rendering charts. It performs no
AI processing, no business analysis, and never communicates with
Gemini, agents, or the Orchestrator. All calculations here are purely
presentational (e.g. counting, formatting) and never replace backend
logic.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.state import WorkflowState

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
# the UI layer stays decoupled from backend internals.
AGENT_RESULT_FIELDS: Dict[str, str] = {
    "Finance": "finance_result",
    "Market": "market_result",
    "Customer": "customer_result",
    "Operations": "operations_result",
    "Risk": "risk_result",
    "Strategy": "strategy_result",
    "Debate": "debate_result",
    "Report": "final_report",
}


def render_empty_chart(message: str = "No data available to display.") -> None:
    """
    Render a neutral placeholder in place of a chart when no data is
    available.

    Args:
        message: The placeholder text to display.
    """
    st.info(message)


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


def render_agent_confidence_chart(state: WorkflowState) -> None:
    """
    Render a bar chart comparing the confidence score reported by each
    completed agent.

    Args:
        state: The WorkflowState containing agent results.
    """
    results = _collect_agent_results(state)

    rows = [
        {"Agent": label, "Confidence": result.get("confidence", 0.0)}
        for label, result in results.items()
        if isinstance(result, dict)
    ]

    if not rows:
        render_empty_chart("No agent confidence scores available yet.")
        return

    df = pd.DataFrame(rows)

    fig = px.bar(
        df,
        x="Agent",
        y="Confidence",
        range_y=[0, 1],
        text="Confidence",
        title="Agent Confidence Scores",
    )
    fig.update_traces(texttemplate="%{text:.0%}", textposition="outside")
    fig.update_layout(yaxis_tickformat=".0%", margin=dict(t=50, b=20))

    st.plotly_chart(fig, use_container_width=True)


def render_agent_completion_chart(state: WorkflowState) -> None:
    """
    Render a donut chart showing how many agents have completed versus
    how many are still pending.

    Args:
        state: The WorkflowState containing agent results.
    """
    results = _collect_agent_results(state)

    completed = sum(1 for result in results.values() if result is not None)
    pending = len(results) - completed

    if completed == 0 and pending == 0:
        render_empty_chart("No agent pipeline data available yet.")
        return

    df = pd.DataFrame(
        {
            "Status": ["Completed", "Pending"],
            "Count": [completed, pending],
        }
    )

    fig = px.pie(
        df,
        names="Status",
        values="Count",
        hole=0.55,
        title="Agent Pipeline Completion",
        color="Status",
        color_discrete_map={"Completed": "#2E8B57", "Pending": "#D3D3D3"},
    )
    fig.update_layout(margin=dict(t=50, b=20))

    st.plotly_chart(fig, use_container_width=True)


def render_execution_timeline(execution_log: List[str]) -> None:
    """
    Render a simple chronological timeline of execution log entries.

    Args:
        execution_log: A list of timestamped, human-readable log
            messages, expected in the format "[timestamp] message".
    """
    if not execution_log:
        render_empty_chart("No execution log entries available yet.")
        return

    rows = []
    for index, entry in enumerate(execution_log):
        timestamp, message = _split_log_entry(entry)
        rows.append({"Step": index + 1, "Timestamp": timestamp, "Event": message})

    df = pd.DataFrame(rows)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=df["Step"],
                y=[1] * len(df),
                mode="markers+text",
                text=df["Event"],
                textposition="top center",
                marker=dict(size=12, color="#4C78A8"),
                hovertext=df["Timestamp"],
                hoverinfo="text",
            )
        ]
    )
    fig.update_yaxes(visible=False, showticklabels=False)
    fig.update_xaxes(title="Execution Step")
    fig.update_layout(
        title="Execution Timeline",
        showlegend=False,
        margin=dict(t=50, b=20),
        height=300,
    )

    st.plotly_chart(fig, use_container_width=True)


def _split_log_entry(entry: str) -> Tuple[str, str]:
    """
    Split a log entry of the form "[timestamp] message" into its
    timestamp and message components.

    Args:
        entry: A single execution log entry.

    Returns:
        A tuple of (timestamp, message). If the entry does not match
        the expected format, the timestamp is empty and the full entry
        is returned as the message.
    """
    if entry.startswith("[") and "]" in entry:
        closing_index = entry.index("]")
        timestamp = entry[1:closing_index]
        message = entry[closing_index + 1:].strip()
        return timestamp, message

    return "", entry


def render_risk_distribution_chart(risk_result: Optional[Dict[str, Any]]) -> None:
    """
    Render a chart summarizing the length/weight of each section within
    the Risk agent's analysis, as a lightweight visual proxy for how
    much attention each risk area received.

    Args:
        risk_result: The structured result dictionary produced by
            RiskAgent, or None if it has not yet completed.
    """
    if not risk_result or not isinstance(risk_result, dict):
        render_empty_chart("No risk assessment available yet.")
        return

    analysis = risk_result.get("analysis", "")

    if not analysis:
        render_empty_chart("No risk assessment content available yet.")
        return

    section_headings = [
        "Executive Summary",
        "Critical Risks",
        "Cross-Functional Risk Assessment",
        "Business Impact Analysis",
        "Risk Mitigation Recommendations",
    ]

    section_lengths = _measure_sections(analysis, section_headings)

    if not any(section_lengths.values()):
        render_empty_chart("Risk assessment content could not be parsed into sections.")
        return

    df = pd.DataFrame(
        {
            "Section": list(section_lengths.keys()),
            "Content Length": list(section_lengths.values()),
        }
    )

    fig = px.bar(
        df,
        x="Content Length",
        y="Section",
        orientation="h",
        title="Risk Assessment Section Coverage",
    )
    fig.update_layout(margin=dict(t=50, b=20), yaxis=dict(autorange="reversed"))

    st.plotly_chart(fig, use_container_width=True)


def _measure_sections(text: str, headings: List[str]) -> Dict[str, int]:
    """
    Measure the approximate character length of each named section
    within a larger block of text, based on heading positions.

    Args:
        text: The full text to analyze.
        headings: An ordered list of section heading strings expected
            to appear within the text.

    Returns:
        A dictionary mapping each heading to the character length of
        its corresponding section. Headings not found are mapped to 0.
    """
    lower_text = text.lower()
    positions: Dict[str, int] = {}

    for heading in headings:
        index = lower_text.find(heading.lower())
        positions[heading] = index

    lengths: Dict[str, int] = {}
    found_positions = sorted(
        (pos for pos in positions.values() if pos != -1)
    )

    for heading in headings:
        start = positions[heading]

        if start == -1:
            lengths[heading] = 0
            continue

        later_positions = [pos for pos in found_positions if pos > start]
        end = later_positions[0] if later_positions else len(text)
        lengths[heading] = max(end - start, 0)

    return lengths


def render_kpi_metrics(state: WorkflowState) -> None:
    """
    Render a row of high-level KPI metrics summarizing pipeline
    progress.

    Args:
        state: The WorkflowState to summarize.
    """
    results = _collect_agent_results(state)

    total_agents = len(results)
    completed_agents = sum(1 for result in results.values() if result is not None)
    error_count = len(state.errors)

    confidences = [
        result.get("confidence")
        for result in results.values()
        if isinstance(result, dict) and result.get("confidence") is not None
    ]
    average_confidence = sum(confidences) / len(confidences) if confidences else None

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Agents Completed", f"{completed_agents}/{total_agents}")

    with col2:
        st.metric("Errors Logged", error_count)

    with col3:
        if average_confidence is not None:
            st.metric("Average Confidence", f"{average_confidence:.0%}")
        else:
            st.metric("Average Confidence", "N/A")

    with col4:
        st.metric("Log Entries", len(state.execution_log))


def render_summary_statistics(state: WorkflowState) -> None:
    """
    Render a compact table summarizing each agent's status and
    confidence score.

    Args:
        state: The WorkflowState to summarize.
    """
    results = _collect_agent_results(state)

    rows = [
        {
            "Agent": label,
            "Status": result.get("status", "unknown") if isinstance(result, dict) else "pending",
            "Confidence": (
                f"{result.get('confidence'):.0%}"
                if isinstance(result, dict) and result.get("confidence") is not None
                else "N/A"
            ),
        }
        for label, result in results.items()
    ]

    if not rows:
        render_empty_chart("No summary statistics available yet.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)