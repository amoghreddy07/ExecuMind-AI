"""
tests/test_memory.py

Unit tests for core.memory.MemoryManager.

These tests validate the existing MemoryManager implementation under
normal and edge-case scenarios, including initialization, all public
API methods, validation behavior, and support for varied value types.
"""

import pytest

from core.memory import MemoryManager, MemoryManagerError


# ----------------------------------------------------------------------
# Initialization tests
# ----------------------------------------------------------------------


def test_new_memory_manager_is_empty() -> None:
    """A freshly created MemoryManager should have no keys."""
    memory = MemoryManager()

    assert memory.is_empty() is True


def test_new_memory_manager_has_size_zero() -> None:
    """A freshly created MemoryManager should report size 0."""
    memory = MemoryManager()

    assert memory.size() == 0


def test_new_memory_manager_to_dict_is_empty() -> None:
    """A freshly created MemoryManager should export an empty dict."""
    memory = MemoryManager()

    assert memory.to_dict() == {}


def test_two_instances_are_independent() -> None:
    """Separate MemoryManager instances should not share state."""
    first_memory = MemoryManager()
    second_memory = MemoryManager()

    first_memory.set("key", "value")

    assert second_memory.contains("key") is False


# ----------------------------------------------------------------------
# set() tests
# ----------------------------------------------------------------------


def test_set_stores_value_under_key() -> None:
    """set() should store a value retrievable via get()."""
    memory = MemoryManager()

    memory.set("name", "ExecuMind")

    assert memory.get("name") == "ExecuMind"


def test_set_increases_size() -> None:
    """set() with a new key should increase the memory size."""
    memory = MemoryManager()

    memory.set("name", "ExecuMind")

    assert memory.size() == 1


def test_set_overwrites_existing_key() -> None:
    """set() called twice on the same key should overwrite the value."""
    memory = MemoryManager()
    memory.set("name", "First")

    memory.set("name", "Second")

    assert memory.get("name") == "Second"


def test_set_overwrite_does_not_increase_size() -> None:
    """Overwriting an existing key via set() should not change size."""
    memory = MemoryManager()
    memory.set("name", "First")

    memory.set("name", "Second")

    assert memory.size() == 1


def test_set_raises_on_none_key() -> None:
    """set() should raise MemoryManagerError when key is None."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.set(None, "value")


def test_set_raises_on_empty_string_key() -> None:
    """set() should raise MemoryManagerError when key is an empty string."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.set("", "value")


def test_set_raises_on_whitespace_only_key() -> None:
    """set() should raise MemoryManagerError when key is only whitespace."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.set("   ", "value")


def test_set_raises_on_non_string_key() -> None:
    """set() should raise MemoryManagerError when key is not a string."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.set(123, "value")  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# get() tests
# ----------------------------------------------------------------------


def test_get_returns_stored_value() -> None:
    """get() should return the value previously stored under a key."""
    memory = MemoryManager()
    memory.set("count", 42)

    assert memory.get("count") == 42


def test_get_returns_default_when_key_missing() -> None:
    """get() should return the provided default when the key is missing."""
    memory = MemoryManager()

    assert memory.get("missing", "fallback") == "fallback"


def test_get_returns_none_by_default_when_key_missing() -> None:
    """get() should return None by default when the key is missing."""
    memory = MemoryManager()

    assert memory.get("missing") is None


def test_get_raises_on_none_key() -> None:
    """get() should raise MemoryManagerError when key is None."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.get(None)


def test_get_raises_on_empty_string_key() -> None:
    """get() should raise MemoryManagerError when key is an empty string."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.get("")


# ----------------------------------------------------------------------
# update() tests
# ----------------------------------------------------------------------


def test_update_changes_existing_value() -> None:
    """update() should change the value of an existing key."""
    memory = MemoryManager()
    memory.set("status", "pending")

    memory.update("status", "complete")

    assert memory.get("status") == "complete"


def test_update_does_not_change_size() -> None:
    """update() should not change the memory size."""
    memory = MemoryManager()
    memory.set("status", "pending")

    memory.update("status", "complete")

    assert memory.size() == 1


def test_update_raises_on_missing_key() -> None:
    """update() should raise MemoryManagerError when key does not exist."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.update("missing", "value")


def test_update_raises_on_empty_key() -> None:
    """update() should raise MemoryManagerError when key is empty."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.update("", "value")


def test_update_raises_on_none_key() -> None:
    """update() should raise MemoryManagerError when key is None."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.update(None, "value")


# ----------------------------------------------------------------------
# remove() tests
# ----------------------------------------------------------------------


def test_remove_deletes_key() -> None:
    """remove() should delete the key from memory."""
    memory = MemoryManager()
    memory.set("temp", "value")

    memory.remove("temp")

    assert memory.contains("temp") is False


def test_remove_decreases_size() -> None:
    """remove() should decrease the memory size by one."""
    memory = MemoryManager()
    memory.set("temp", "value")

    memory.remove("temp")

    assert memory.size() == 0


def test_remove_raises_on_missing_key() -> None:
    """remove() should raise MemoryManagerError when key does not exist."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.remove("missing")


def test_remove_raises_on_empty_key() -> None:
    """remove() should raise MemoryManagerError when key is empty."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.remove("")


def test_remove_raises_on_none_key() -> None:
    """remove() should raise MemoryManagerError when key is None."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.remove(None)


# ----------------------------------------------------------------------
# contains() tests
# ----------------------------------------------------------------------


def test_contains_returns_true_for_existing_key() -> None:
    """contains() should return True when the key exists."""
    memory = MemoryManager()
    memory.set("present", "value")

    assert memory.contains("present") is True


def test_contains_returns_false_for_missing_key() -> None:
    """contains() should return False when the key does not exist."""
    memory = MemoryManager()

    assert memory.contains("absent") is False


def test_contains_raises_on_empty_key() -> None:
    """contains() should raise MemoryManagerError when key is empty."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.contains("")


def test_contains_raises_on_none_key() -> None:
    """contains() should raise MemoryManagerError when key is None."""
    memory = MemoryManager()

    with pytest.raises(MemoryManagerError):
        memory.contains(None)


# ----------------------------------------------------------------------
# keys(), values(), items() tests
# ----------------------------------------------------------------------


def test_keys_returns_all_stored_keys() -> None:
    """keys() should return a view containing all stored keys."""
    memory = MemoryManager()
    memory.set("a", 1)
    memory.set("b", 2)

    assert set(memory.keys()) == {"a", "b"}


def test_keys_is_empty_for_new_memory() -> None:
    """keys() should return an empty view for a new MemoryManager."""
    memory = MemoryManager()

    assert list(memory.keys()) == []


def test_values_returns_all_stored_values() -> None:
    """values() should return a view containing all stored values."""
    memory = MemoryManager()
    memory.set("a", 1)
    memory.set("b", 2)

    assert set(memory.values()) == {1, 2}


def test_values_is_empty_for_new_memory() -> None:
    """values() should return an empty view for a new MemoryManager."""
    memory = MemoryManager()

    assert list(memory.values()) == []


def test_items_returns_all_key_value_pairs() -> None:
    """items() should return a view containing all key-value pairs."""
    memory = MemoryManager()
    memory.set("a", 1)
    memory.set("b", 2)

    assert dict(memory.items()) == {"a": 1, "b": 2}


def test_items_is_empty_for_new_memory() -> None:
    """items() should return an empty view for a new MemoryManager."""
    memory = MemoryManager()

    assert list(memory.items()) == []


# ----------------------------------------------------------------------
# clear() tests
# ----------------------------------------------------------------------


def test_clear_removes_all_keys() -> None:
    """clear() should remove every key from memory."""
    memory = MemoryManager()
    memory.set("a", 1)
    memory.set("b", 2)

    memory.clear()

    assert memory.is_empty() is True


def test_clear_resets_size_to_zero() -> None:
    """clear() should reset the memory size to zero."""
    memory = MemoryManager()
    memory.set("a", 1)

    memory.clear()

    assert memory.size() == 0


def test_clear_on_already_empty_memory_does_not_raise() -> None:
    """clear() on an already-empty MemoryManager should not raise."""
    memory = MemoryManager()

    memory.clear()

    assert memory.is_empty() is True


# ----------------------------------------------------------------------
# size() tests
# ----------------------------------------------------------------------


def test_size_reflects_number_of_keys() -> None:
    """size() should reflect the current number of stored keys."""
    memory = MemoryManager()
    memory.set("a", 1)
    memory.set("b", 2)
    memory.set("c", 3)

    assert memory.size() == 3


def test_size_decreases_after_remove() -> None:
    """size() should decrease after a key is removed."""
    memory = MemoryManager()
    memory.set("a", 1)
    memory.set("b", 2)

    memory.remove("a")

    assert memory.size() == 1


# ----------------------------------------------------------------------
# is_empty() tests
# ----------------------------------------------------------------------


def test_is_empty_true_when_no_keys() -> None:
    """is_empty() should return True when memory has no keys."""
    memory = MemoryManager()

    assert memory.is_empty() is True


def test_is_empty_false_when_keys_present() -> None:
    """is_empty() should return False when memory has at least one key."""
    memory = MemoryManager()
    memory.set("a", 1)

    assert memory.is_empty() is False


# ----------------------------------------------------------------------
# to_dict() tests
# ----------------------------------------------------------------------


def test_to_dict_reflects_stored_values() -> None:
    """to_dict() should return a dictionary matching the stored values."""
    memory = MemoryManager()
    memory.set("a", 1)
    memory.set("b", 2)

    assert memory.to_dict() == {"a": 1, "b": 2}


def test_to_dict_returns_a_copy_not_the_internal_store() -> None:
    """to_dict() should return a copy, so mutating it does not affect memory."""
    memory = MemoryManager()
    memory.set("a", 1)

    exported = memory.to_dict()
    exported["a"] = 999

    assert memory.get("a") == 1


# ----------------------------------------------------------------------
# Value type edge cases
# ----------------------------------------------------------------------


def test_set_and_get_string_value() -> None:
    """MemoryManager should correctly store and retrieve string values."""
    memory = MemoryManager()

    memory.set("greeting", "hello")

    assert memory.get("greeting") == "hello"


def test_set_and_get_integer_value() -> None:
    """MemoryManager should correctly store and retrieve integer values."""
    memory = MemoryManager()

    memory.set("count", 10)

    assert memory.get("count") == 10


def test_set_and_get_float_value() -> None:
    """MemoryManager should correctly store and retrieve float values."""
    memory = MemoryManager()

    memory.set("ratio", 3.14)

    assert memory.get("ratio") == 3.14


def test_set_and_get_boolean_value() -> None:
    """MemoryManager should correctly store and retrieve boolean values."""
    memory = MemoryManager()

    memory.set("flag", True)

    assert memory.get("flag") is True


def test_set_and_get_dict_value() -> None:
    """MemoryManager should correctly store and retrieve dict values."""
    memory = MemoryManager()
    payload = {"nested": "value"}

    memory.set("config", payload)

    assert memory.get("config") == {"nested": "value"}


def test_set_and_get_list_value() -> None:
    """MemoryManager should correctly store and retrieve list values."""
    memory = MemoryManager()

    memory.set("items", [1, 2, 3])

    assert memory.get("items") == [1, 2, 3]


def test_set_and_get_none_value() -> None:
    """MemoryManager should correctly store and retrieve an explicit None value."""
    memory = MemoryManager()

    memory.set("empty", None)

    assert memory.contains("empty") is True
    assert memory.get("empty") is None


def test_get_default_not_returned_when_stored_value_is_none() -> None:
    """get() should return the stored None, not the default, when a key exists with value None."""
    memory = MemoryManager()
    memory.set("empty", None)

    assert memory.get("empty", "fallback") is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])