"""
app.py

Streamlit entry point for ExecuMind AI.

This module is responsible ONLY for connecting the user interface to
the existing backend (WorkflowState + Orchestrator). It contains no
business logic, no AI logic, and never communicates with Gemini
directly. All AI execution happens through the Orchestrator.
"""

import logging
import uuid
from typing import Optional

import streamlit as st

from core.state import WorkflowState
from core.orchestrator import Orchestrator, OrchestratorError

logger = logging.getLogger(__name__)





if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def configure_page() -> None:
    """
    Configure Streamlit page-level settings such as title, icon, and
    layout.
    """
    st.set_page_config(
        page_title="ExecuMind AI",
        page_icon="🧭",
        layout="wide",
    )


def render_header() -> None:
    """
    Render the application title and a short descriptive caption.
    """
    st.title("ExecuMind AI")
    st.caption(
        "An enterprise executive intelligence platform. Submit a "
        "business question and let the executive board of AI agents "
        "analyze it end-to-end."
    )


def render_query_input() -> str:
    """
    Render the text area used to collect the user's business query.

    Returns:
        The business query text entered by the user.
    """
    return st.text_area(
        label="Business Query",
        placeholder=(
            "e.g. Should we expand into the European market next year?"
        ),
        height=150,
    )


def build_workflow_state(user_query: str) -> WorkflowState:
    """
    Create a new WorkflowState for a single execution of the pipeline.

    Args:
        user_query: The business query submitted by the user.

    Returns:
        A freshly initialized WorkflowState instance.
    """
    return WorkflowState(
        user_query=user_query.strip(),
        conversation_id=str(uuid.uuid4()),
    )


def run_workflow(state: WorkflowState) -> WorkflowState:
    """
    Execute the full agent pipeline for the given WorkflowState.

    Args:
        state: The WorkflowState to run through the Orchestrator.

    Returns:
        The updated WorkflowState after the pipeline completes.

    Raises:
        OrchestratorError: If any agent in the pipeline fails.
    """
    orchestrator = Orchestrator()
    return orchestrator.run(state)


def render_final_report(state: WorkflowState) -> None:
    """
    Display the final executive report, including its executive
    summary and full analysis.

    Args:
        state: The completed WorkflowState containing the final report.
    """
    final_report = state.final_report

    if not final_report:
        st.warning("No final report was generated.")
        return

    st.subheader("Executive Summary")
    st.write(final_report.get("summary", "No summary available."))

    st.subheader("Full Executive Report")
    st.write(final_report.get("analysis", "No detailed report available."))


def render_execution_log(state: WorkflowState) -> None:
    """
    Display the execution log inside an expandable section.

    Args:
        state: The WorkflowState containing the execution log.
    """
    with st.expander("Execution Log"):
        if not state.execution_log:
            st.write("No execution log entries recorded.")
            return

        for entry in state.execution_log:
            st.text(entry)


def render_errors(state: WorkflowState) -> None:
    """
    Display any errors recorded on the WorkflowState, if present.

    Args:
        state: The WorkflowState to inspect for errors.
    """
    if state.errors:
        with st.expander("Errors"):
            for error in state.errors:
                st.text(error)


def execute_and_render(user_query: str) -> None:
    """
    Run the full pipeline for a given user query and render the results
    in the Streamlit UI, handling success and failure gracefully.

    Args:
        user_query: The business query submitted by the user.
    """
    state = build_workflow_state(user_query)

    with st.spinner("Running the executive board meeting..."):
        try:
            state = run_workflow(state)
        except OrchestratorError as exc:
            logger.error("Orchestrator failed: %s", exc)
            st.error(f"The executive board meeting could not be completed: {exc}")
            render_execution_log(state)
            render_errors(state)
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error during workflow execution.")
            st.error(f"An unexpected error occurred: {exc}")
            render_execution_log(state)
            render_errors(state)
            return

    st.success("Executive board meeting completed successfully.")
    render_final_report(state)
    render_execution_log(state)
    render_errors(state)


def validate_query(user_query: Optional[str]) -> bool:
    """
    Validate that the user has provided a non-empty business query.

    Args:
        user_query: The raw text entered by the user.

    Returns:
        True if the query is valid, False otherwise.
    """
    if not user_query or not user_query.strip():
        st.warning("Please enter a business query before running the board meeting.")
        return False

    return True


def main() -> None:
    """
    Application entry point. Wires together the Streamlit UI with the
    ExecuMind AI backend.
    """
    configure_page()
    render_header()

    user_query = render_query_input()

    if st.button("Run Executive Board Meeting"):
        if validate_query(user_query):
            execute_and_render(user_query)


if __name__ == "__main__":
    main()