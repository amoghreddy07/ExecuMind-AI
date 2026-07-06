"""
core/memory.py

MemoryManager: shared in-memory coordination layer for ExecuMind AI.

Unlike WorkflowState, which stores the results of a single workflow
execution, MemoryManager stores reusable context and shared
information that multiple agents may access during a single
execution. It performs no AI reasoning, makes no Gemini calls, and
never analyzes business data -- it exists purely as a centralized
key-value memory service.
"""

import logging
from typing import Any, Dict, ItemsView, KeysView, List, ValuesView

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class MemoryManagerError(Exception):
    """Raised when the MemoryManager receives an invalid request."""


class MemoryManager:
    """
    Centralized, in-memory key-value coordination layer.

    MemoryManager holds a single private dictionary and exposes a
    clean, reusable API for storing, retrieving, updating, and
    removing shared values that multiple agents may need during a
    single execution (e.g. cached lookups, cross-agent hints,
    temporary flags).

    MemoryManager is fully independent from WorkflowState. It never
    reads from or writes to WorkflowState, and WorkflowState never
    reads from or writes to MemoryManager. It is a pure, in-memory
    coordination utility, designed to make future extensions (e.g.
    namespacing, TTL support, agent-scoped memory) easy to add without
    touching WorkflowState or the Orchestrator.
    """

    def __init__(self) -> None:
        """
        Initialize the MemoryManager with an empty internal store.
        """
        self._memory: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set(self, key: str, value: Any) -> None:
        """
        Store a value under the given key, overwriting any existing
        value.

        Args:
            key: The key under which to store the value.
            value: The value to store.

        Raises:
            MemoryManagerError: If key is empty or invalid.
        """
        self._validate_key(key)
        self._memory[key] = value
        logger.info("MemoryManager: set key '%s'", key)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Retrieve the value stored under the given key.

        Args:
            key: The key to look up.
            default: The value to return if the key is not present.

        Returns:
            The stored value, or default if the key does not exist.

        Raises:
            MemoryManagerError: If key is empty or invalid.
        """
        self._validate_key(key)
        return self._memory.get(key, default)

    def update(self, key: str, value: Any) -> None:
        """
        Update the value of an existing key.

        Args:
            key: The key whose value should be updated.
            value: The new value to store.

        Raises:
            MemoryManagerError: If key is empty, invalid, or does not
                already exist in memory.
        """
        self._validate_key(key)
        self._validate_exists(key)

        self._memory[key] = value
        logger.info("MemoryManager: updated key '%s'", key)

    def remove(self, key: str) -> None:
        """
        Remove a key and its associated value from memory.

        Args:
            key: The key to remove.

        Raises:
            MemoryManagerError: If key is empty, invalid, or does not
                exist in memory.
        """
        self._validate_key(key)
        self._validate_exists(key)

        del self._memory[key]
        logger.info("MemoryManager: removed key '%s'", key)

    def contains(self, key: str) -> bool:
        """
        Check whether a key exists in memory.

        Args:
            key: The key to check.

        Returns:
            True if the key exists, False otherwise.

        Raises:
            MemoryManagerError: If key is empty or invalid.
        """
        self._validate_key(key)
        return key in self._memory

    def keys(self) -> KeysView[str]:
        """
        Retrieve all keys currently stored in memory.

        Returns:
            A view of all keys in memory.
        """
        return self._memory.keys()

    def values(self) -> ValuesView[Any]:
        """
        Retrieve all values currently stored in memory.

        Returns:
            A view of all values in memory.
        """
        return self._memory.values()

    def items(self) -> ItemsView[str, Any]:
        """
        Retrieve all key-value pairs currently stored in memory.

        Returns:
            A view of all key-value pairs in memory.
        """
        return self._memory.items()

    def clear(self) -> None:
        """
        Remove all keys and values from memory.
        """
        self._memory.clear()
        logger.info("MemoryManager: cleared all memory.")

    def size(self) -> int:
        """
        Get the number of keys currently stored in memory.

        Returns:
            The number of stored keys.
        """
        return len(self._memory)

    def is_empty(self) -> bool:
        """
        Check whether memory currently holds any keys.

        Returns:
            True if memory is empty, False otherwise.
        """
        return len(self._memory) == 0

    def to_dict(self) -> Dict[str, Any]:
        """
        Export the entire memory store as a plain dictionary.

        Returns:
            A shallow copy of the internal memory dictionary.
        """
        return dict(self._memory)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_key(key: str) -> None:
        """
        Ensure a key is a valid, non-empty string.

        Args:
            key: The key to validate.

        Raises:
            MemoryManagerError: If key is None, not a string, or empty
                after stripping whitespace.
        """
        if key is None or not isinstance(key, str):
            raise MemoryManagerError(
                "MemoryManager: key must be a non-empty string."
            )

        if not key.strip():
            raise MemoryManagerError(
                "MemoryManager: key must be a non-empty string."
            )

    def _validate_exists(self, key: str) -> None:
        """
        Ensure a key already exists in memory.

        Args:
            key: The key to check.

        Raises:
            MemoryManagerError: If key does not exist in memory.
        """
        if key not in self._memory:
            raise MemoryManagerError(
                f"MemoryManager: key '{key}' does not exist in memory."
            )