"""
tests/test_workflow_state.py

Unit tests for core.state.WorkflowState.

These tests validate the existing WorkflowState implementation under
normal and edge-case scenarios, including default initialization,
field storage, and the behavior of add_log() and add_error().
"""

from datetime import datetime

import pytest

from core.state import WorkflowState


# ----------------------------------------------------------------------
# Initialization tests
# ----------------------------------------------------------------------


def test_default_initialization_sets_empty_user_query() -> None:
    """A freshly created WorkflowState should have an empty user_query."""
    state = WorkflowState()

    assert state.user_query == ""


def test_default_initialization_sets_empty_conversation_id() -> None:
    """A freshly created WorkflowState should have an empty conversation_id."""
    state = WorkflowState()

    assert state.conversation_id == ""


def test_default_initialization_sets_timestamp_to_datetime() -> None:
    """A freshly created WorkflowState should have a datetime timestamp."""
    state = WorkflowState()

    assert isinstance(state.timestamp, datetime)


def test_default_initialization_sets_finance_result_to_none() -> None:
    """finance_result should default to None."""
    state = WorkflowState()

    assert state.finance_result is None


def test_default_initialization_sets_market_result_to_none() -> None:
    """market_result should default to None."""
    state = WorkflowState()

    assert state.market_result is None


def test_default_initialization_sets_customer_result_to_none() -> None:
    """customer_result should default to None."""
    state = WorkflowState()

    assert state.customer_result is None


def test_default_initialization_sets_operations_result_to_none() -> None:
    """operations_result should default to None."""
    state = WorkflowState()

    assert state.operations_result is None


def test_default_initialization_sets_risk_result_to_none() -> None:
    """risk_result should default to None."""
    state = WorkflowState()

    assert state.risk_result is None


def test_default_initialization_sets_strategy_result_to_none() -> None:
    """strategy_result should default to None."""
    state = WorkflowState()

    assert state.strategy_result is None


def test_default_initialization_sets_debate_result_to_none() -> None:
    """debate_result should default to None."""
    state = WorkflowState()

    assert state.debate_result is None


def test_default_initialization_sets_final_report_to_none() -> None:
    """final_report should default to None."""
    state = WorkflowState()

    assert state.final_report is None


def test_default_initialization_sets_empty_metadata_dict() -> None:
    """metadata should default to an empty dictionary."""
    state = WorkflowState()

    assert state.metadata == {}


def test_default_initialization_sets_empty_errors_list() -> None:
    """errors should default to an empty list."""
    state = WorkflowState()

    assert state.errors == []


def test_default_initialization_sets_empty_execution_log_list() -> None:
    """execution_log should default to an empty list."""
    state = WorkflowState()

    assert state.execution_log == []


def test_each_instance_gets_independent_mutable_defaults() -> None:
    """Two separate instances should not share the same mutable defaults."""
    first_state = WorkflowState()
    second_state = WorkflowState()

    first_state.errors.append("boom")
    first_state.execution_log.append("event")
    first_state.metadata["key"] = "value"

    assert second_state.errors == []
    assert second_state.execution_log == []
    assert second_state.metadata == {}


# ----------------------------------------------------------------------
# Field storage tests
# ----------------------------------------------------------------------


def test_user_query_is_stored_correctly() -> None:
    """user_query passed to the constructor should be stored as-is."""
    state = WorkflowState(user_query="Should we expand into Europe?")

    assert state.user_query == "Should we expand into Europe?"


def test_conversation_id_is_stored_correctly() -> None:
    """conversation_id passed to the constructor should be stored as-is."""
    state = WorkflowState(conversation_id="abc-123")

    assert state.conversation_id == "abc-123"


# ----------------------------------------------------------------------
# add_log() tests
# ----------------------------------------------------------------------


def test_add_log_appends_single_entry() -> None:
    """add_log() should append exactly one entry to execution_log."""
    state = WorkflowState()

    state.add_log("Finance agent completed.")

    assert len(state.execution_log) == 1


def test_add_log_entry_contains_message() -> None:
    """The appended log entry should contain the original message."""
    state = WorkflowState()

    state.add_log("Finance agent completed.")

    assert "Finance agent completed." in state.execution_log[0]


def test_add_log_entry_is_timestamped() -> None:
    """The appended log entry should be prefixed with a bracketed timestamp."""
    state = WorkflowState()

    state.add_log("Finance agent completed.")

    entry = state.execution_log[0]
    assert entry.startswith("[")
    assert "]" in entry


def test_add_log_multiple_entries_preserves_order() -> None:
    """Multiple add_log() calls should preserve chronological order."""
    state = WorkflowState()

    state.add_log("First event.")
    state.add_log("Second event.")
    state.add_log("Third event.")

    assert len(state.execution_log) == 3
    assert "First event." in state.execution_log[0]
    assert "Second event." in state.execution_log[1]
    assert "Third event." in state.execution_log[2]


def test_add_log_on_empty_log_starts_with_one_entry() -> None:
    """Calling add_log() once on an empty log should result in one entry."""
    state = WorkflowState()
    assert state.execution_log == []

    state.add_log("Only event.")

    assert len(state.execution_log) == 1


# ----------------------------------------------------------------------
# add_error() tests
# ----------------------------------------------------------------------


def test_add_error_appends_single_entry() -> None:
    """add_error() should append exactly one entry to errors."""
    state = WorkflowState()

    state.add_error("Finance agent failed.")

    assert len(state.errors) == 1


def test_add_error_entry_contains_message() -> None:
    """The appended error entry should contain the original message."""
    state = WorkflowState()

    state.add_error("Finance agent failed.")

    assert "Finance agent failed." in state.errors[0]


def test_add_error_entry_is_timestamped() -> None:
    """The appended error entry should be prefixed with a bracketed timestamp."""
    state = WorkflowState()

    state.add_error("Finance agent failed.")

    entry = state.errors[0]
    assert entry.startswith("[")
    assert "]" in entry


def test_add_error_multiple_entries_preserves_order() -> None:
    """Multiple add_error() calls should preserve chronological order."""
    state = WorkflowState()

    state.add_error("First error.")
    state.add_error("Second error.")
    state.add_error("Third error.")

    assert len(state.errors) == 3
    assert "First error." in state.errors[0]
    assert "Second error." in state.errors[1]
    assert "Third error." in state.errors[2]


def test_add_error_on_empty_errors_starts_with_one_entry() -> None:
    """Calling add_error() once on an empty errors list should result in one entry."""
    state = WorkflowState()
    assert state.errors == []

    state.add_error("Only error.")

    assert len(state.errors) == 1


# ----------------------------------------------------------------------
# clear() tests
# ----------------------------------------------------------------------


def test_clear_resets_agent_results_to_none() -> None:
    """clear() should reset all agent result fields to None."""
    state = WorkflowState()
    state.finance_result = {"total_revenue": 100.0}
    state.market_result = {"share": 0.2}
    state.customer_result = {"sentiment": "positive"}
    state.operations_result = {"efficiency": 0.9}
    state.risk_result = {"level": "low"}
    state.strategy_result = {"plan": "expand"}
    state.debate_result = {"consensus": True}
    state.final_report = {"summary": "Looks good."}

    state.clear()

    assert state.finance_result is None
    assert state.market_result is None
    assert state.customer_result is None
    assert state.operations_result is None
    assert state.risk_result is None
    assert state.strategy_result is None
    assert state.debate_result is None
    assert state.final_report is None


def test_clear_resets_metadata_errors_and_execution_log() -> None:
    """clear() should reset metadata, errors, and execution_log."""
    state = WorkflowState()
    state.metadata["model"] = "gemini-1.5-pro"
    state.add_error("Something failed.")
    state.add_log("Something happened.")

    state.clear()

    assert state.metadata == {}
    assert state.errors == []
    assert state.execution_log == []


def test_clear_preserves_user_query_conversation_id_and_timestamp() -> None:
    """clear() should preserve user_query, conversation_id, and timestamp."""
    state = WorkflowState(user_query="Expand to Europe?", conversation_id="abc-123")
    original_timestamp = state.timestamp

    state.add_log("Some event.")
    state.clear()

    assert state.user_query == "Expand to Europe?"
    assert state.conversation_id == "abc-123"
    assert state.timestamp == original_timestamp


# ----------------------------------------------------------------------
# to_dict() tests
# ----------------------------------------------------------------------


def test_to_dict_contains_all_expected_keys() -> None:
    """to_dict() should return a dictionary with all expected keys."""
    state = WorkflowState()

    result = state.to_dict()

    expected_keys = {
        "user_query",
        "conversation_id",
        "timestamp",
        "finance_result",
        "market_result",
        "customer_result",
        "operations_result",
        "risk_result",
        "strategy_result",
        "debate_result",
        "final_report",
        "metadata",
        "errors",
        "execution_log",
    }
    assert set(result.keys()) == expected_keys


def test_to_dict_reflects_current_field_values() -> None:
    """to_dict() should reflect the current values of the state's fields."""
    state = WorkflowState(user_query="Test query", conversation_id="conv-1")
    state.finance_result = {"total_revenue": 500.0}
    state.add_log("Log entry.")
    state.add_error("Error entry.")

    result = state.to_dict()

    assert result["user_query"] == "Test query"
    assert result["conversation_id"] == "conv-1"
    assert result["finance_result"] == {"total_revenue": 500.0}
    assert len(result["execution_log"]) == 1
    assert len(result["errors"]) == 1


def test_to_dict_serializes_timestamp_as_isoformat_string() -> None:
    """to_dict() should serialize the timestamp as an ISO-format string."""
    state = WorkflowState()

    result = state.to_dict()

    assert isinstance(result["timestamp"], str)
    assert result["timestamp"] == state.timestamp.isoformat()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])