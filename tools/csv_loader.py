"""
tools/csv_loader.py

CSVLoader: single gateway for loading business datasets into
ExecuMind AI.

Every tool, service, or agent that needs CSV data should obtain it
through this module. No other module should read CSV files directly.
This module only loads and inspects datasets; it never cleans,
transforms, or analyzes them.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class CSVLoaderError(Exception):
    """Raised when a CSV file cannot be located, read, or parsed."""


class CSVLoader:
    """
    Reusable CSV loading utility with an internal cache.

    CSVLoader is the single data access layer for CSV-based datasets
    used across ExecuMind AI. It validates file existence and format,
    loads data into pandas DataFrames, caches previously loaded
    datasets by resolved file path, and exposes helper methods for
    inspecting a loaded dataset without re-reading it from disk.

    This class performs no data cleaning, no transformation, and no
    business analysis. It only loads and describes datasets as-is.
    """

    def __init__(self) -> None:
        """Initialize the CSVLoader with an empty internal cache."""
        self._cache: Dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load a CSV file into a pandas DataFrame, using the cache when
        available.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The loaded pandas DataFrame.

        Raises:
            CSVLoaderError: If the file is missing, unreadable, empty,
                not a CSV, or cannot be parsed by pandas.
        """
        resolved_path = self._resolve_path(filepath)
        cache_key = str(resolved_path)

        if cache_key in self._cache:
            logger.info("CSVLoader: returning cached dataset for %s", cache_key)
            return self._cache[cache_key]

        dataframe = self._read_csv(resolved_path)
        self._cache[cache_key] = dataframe

        logger.info("CSVLoader: loaded dataset %s", cache_key)
        return dataframe

    def reload_csv(self, filepath: str) -> pd.DataFrame:
        """
        Force a fresh read of a CSV file from disk, bypassing the
        cache, and update the cache with the new result.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The freshly loaded pandas DataFrame.

        Raises:
            CSVLoaderError: If the file is missing, unreadable, empty,
                not a CSV, or cannot be parsed by pandas.
        """
        resolved_path = self._resolve_path(filepath)
        cache_key = str(resolved_path)

        dataframe = self._read_csv(resolved_path)
        self._cache[cache_key] = dataframe

        logger.info("CSVLoader: reloaded dataset %s", cache_key)
        return dataframe

    def clear_cache(self) -> None:
        """
        Clear all cached datasets, forcing subsequent loads to read
        from disk.
        """
        self._cache.clear()
        logger.info("CSVLoader: cache cleared")

    def is_loaded(self, filepath: str) -> bool:
        """
        Check whether a CSV file is currently present in the cache.

        Args:
            filepath: Path to the CSV file.

        Returns:
            True if the dataset is cached, False otherwise.
        """
        cache_key = str(Path(filepath).expanduser().resolve())
        return cache_key in self._cache

    def get_loaded_files(self) -> List[str]:
        """
        List the file paths of all currently cached datasets.

        Returns:
            A list of resolved file path strings for cached datasets.
        """
        return list(self._cache.keys())

    def get_dataset_info(self, filepath: str) -> Dict[str, object]:
        """
        Retrieve descriptive information about a loaded dataset.

        Args:
            filepath: Path to the CSV file.

        Returns:
            A dictionary containing the filename, number of rows,
            number of columns, column names, and memory usage.

        Raises:
            CSVLoaderError: If the file cannot be loaded.
        """
        dataframe = self.load_csv(filepath)
        resolved_path = self._resolve_path(filepath)

        return {
            "filename": resolved_path.name,
            "rows": dataframe.shape[0],
            "columns": dataframe.shape[1],
            "column_names": list(dataframe.columns),
            "memory_usage_bytes": int(dataframe.memory_usage(deep=True).sum()),
        }

    def get_columns(self, filepath: str) -> List[str]:
        """
        Retrieve the column names of a loaded dataset.

        Args:
            filepath: Path to the CSV file.

        Returns:
            A list of column names.

        Raises:
            CSVLoaderError: If the file cannot be loaded.
        """
        dataframe = self.load_csv(filepath)
        return list(dataframe.columns)

    def get_shape(self, filepath: str) -> Dict[str, int]:
        """
        Retrieve the shape (row and column count) of a loaded dataset.

        Args:
            filepath: Path to the CSV file.

        Returns:
            A dictionary with "rows" and "columns" keys.

        Raises:
            CSVLoaderError: If the file cannot be loaded.
        """
        dataframe = self.load_csv(filepath)
        rows, columns = dataframe.shape

        return {"rows": rows, "columns": columns}

    def preview(self, filepath: str, rows: int = 5) -> pd.DataFrame:
        """
        Retrieve a preview of the first N rows of a loaded dataset.

        Args:
            filepath: Path to the CSV file.
            rows: The number of rows to preview. Defaults to 5.

        Returns:
            A pandas DataFrame containing at most `rows` rows.

        Raises:
            CSVLoaderError: If the file cannot be loaded, or if `rows`
                is negative.
        """
        if rows < 0:
            raise CSVLoaderError(
                f"CSVLoader: preview row count must be non-negative, got {rows}."
            )

        dataframe = self.load_csv(filepath)
        return dataframe.head(rows)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_path(filepath: str) -> Path:
        """
        Resolve and validate the existence, type, and extension of a
        file path.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The resolved, absolute Path object.

        Raises:
            CSVLoaderError: If filepath is empty, the file does not
                exist, is not a file, or does not have a .csv
                extension.
        """
        if not filepath or not str(filepath).strip():
            raise CSVLoaderError("CSVLoader: filepath must not be empty.")

        resolved_path = Path(filepath).expanduser().resolve()

        if not resolved_path.exists():
            raise CSVLoaderError(f"CSVLoader: file not found: {resolved_path}")

        if not resolved_path.is_file():
            raise CSVLoaderError(f"CSVLoader: path is not a file: {resolved_path}")

        if resolved_path.suffix.lower() != ".csv":
            raise CSVLoaderError(
                f"CSVLoader: file is not a CSV: {resolved_path}"
            )

        if resolved_path.stat().st_size == 0:
            raise CSVLoaderError(f"CSVLoader: file is empty: {resolved_path}")

        return resolved_path

    @staticmethod
    def _read_csv(resolved_path: Path) -> pd.DataFrame:
        """
        Read a validated CSV file from disk into a pandas DataFrame.

        Args:
            resolved_path: The resolved, validated Path to the CSV
                file.

        Returns:
            The loaded pandas DataFrame.

        Raises:
            CSVLoaderError: If pandas cannot parse the file, the file
                is unreadable, or the resulting DataFrame is empty.
        """
        try:
            dataframe = pd.read_csv(resolved_path)
        except pd.errors.EmptyDataError as exc:
            raise CSVLoaderError(
                f"CSVLoader: file contains no data: {resolved_path}"
            ) from exc
        except pd.errors.ParserError as exc:
            raise CSVLoaderError(
                f"CSVLoader: failed to parse CSV file: {resolved_path} ({exc})"
            ) from exc
        except PermissionError as exc:
            raise CSVLoaderError(
                f"CSVLoader: file is not readable: {resolved_path}"
            ) from exc
        except OSError as exc:
            raise CSVLoaderError(
                f"CSVLoader: failed to read file: {resolved_path} ({exc})"
            ) from exc

        if dataframe.empty:
            raise CSVLoaderError(
                f"CSVLoader: dataset contains no rows: {resolved_path}"
            )

        return dataframe