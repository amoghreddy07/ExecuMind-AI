"""
tools/search_tool.py

SearchTool: reusable dataset search and filtering utility for
ExecuMind AI.

SearchTool searches, filters, locates, and retrieves information from
datasets. It performs no AI reasoning, no executive analysis, and
never communicates with Gemini or generates reports. It never modifies,
cleans, or infers missing values in the underlying dataset. All
dataset loading goes through CSVLoader; this module never reads CSV
files directly.
"""

import logging
from typing import Dict, List, Optional, Union

import pandas as pd

from tools.csv_loader import CSVLoader, CSVLoaderError

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class SearchToolError(Exception):
    """Raised when a dataset search or filter operation cannot be
    performed."""


class SearchTool:
    """
    Reusable dataset search and filtering utility.

    SearchTool loads a dataset via CSVLoader and exposes methods for
    exact matching, partial string matching, numeric filtering, range
    filtering, and unique value lookup. It performs no interpretation,
    no analysis, and never modifies the underlying dataset.
    """

    def __init__(self, loader: Optional[CSVLoader] = None) -> None:
        """
        Initialize the SearchTool.

        Args:
            loader: An optional CSVLoader instance to reuse. If not
                provided, a new CSVLoader is created internally.
        """
        self._loader: CSVLoader = loader or CSVLoader()
        self._filepath: Optional[str] = None
        self._dataframe: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API — loading and validation
    # ------------------------------------------------------------------

    def load_dataset(self, filepath: str) -> pd.DataFrame:
        """
        Load a dataset through CSVLoader and store it for subsequent
        search and filter operations.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The loaded pandas DataFrame.

        Raises:
            SearchToolError: If the dataset cannot be loaded.
        """
        try:
            self._dataframe = self._loader.load_csv(filepath)
        except CSVLoaderError as exc:
            raise SearchToolError(f"SearchTool: failed to load dataset: {exc}") from exc

        self._filepath = filepath
        logger.info("SearchTool: dataset loaded from %s", filepath)

        return self._dataframe

    def validate_dataset(self) -> None:
        """
        Validate that a dataset has been loaded and is usable.

        Raises:
            SearchToolError: If no dataset has been loaded or the
                dataset is empty.
        """
        self._validate_loaded()

    # ------------------------------------------------------------------
    # Public API — search
    # ------------------------------------------------------------------

    def search_columns(self, keyword: str) -> Dict[str, object]:
        """
        Search column names for a given keyword (case-insensitive,
        partial match).

        Args:
            keyword: The keyword to search for within column names.

        Returns:
            A dictionary with "matching_columns" and "matches_found"
            keys.

        Raises:
            SearchToolError: If the dataset has not been loaded or
                keyword is empty.
        """
        self._validate_loaded()
        self._validate_search_value(keyword, "keyword")

        matching_columns = self._find_matching_columns(keyword)

        return {
            "matching_columns": matching_columns,
            "matches_found": len(matching_columns),
        }

    def search_values(self, column: str, value: object) -> Dict[str, object]:
        """
        Search a column for exact matches of a given value.

        Args:
            column: The column name to search within.
            value: The exact value to search for.

        Returns:
            A dictionary with "matches_found" and "matching_rows" keys,
            where "matching_rows" is a list of matching records as
            dictionaries.

        Raises:
            SearchToolError: If the dataset has not been loaded or the
                column does not exist.
        """
        self._validate_column(column)

        matches = self._dataframe[self._dataframe[column] == value]

        return self._build_search_result(matches)

    def search_contains(self, column: str, keyword: str) -> Dict[str, object]:
        """
        Search a column for values that contain a given keyword
        (case-insensitive, partial match).

        Args:
            column: The column name to search within.
            keyword: The substring to search for.

        Returns:
            A dictionary with "matches_found" and "matching_rows" keys.

        Raises:
            SearchToolError: If the dataset has not been loaded, the
                column does not exist, or keyword is empty.
        """
        self._validate_column(column)
        self._validate_search_value(keyword, "keyword")

        matches = self._dataframe[
            self._dataframe[column]
            .astype(str)
            .str.contains(keyword, case=False, na=False)
        ]

        return self._build_search_result(matches)

    # ------------------------------------------------------------------
    # Public API — filtering
    # ------------------------------------------------------------------

    def filter_equals(self, column: str, value: object) -> pd.DataFrame:
        """
        Filter rows where a column exactly equals a given value.

        Args:
            column: The column name to filter on.
            value: The value to match exactly.

        Returns:
            A pandas DataFrame containing only the matching rows.

        Raises:
            SearchToolError: If the dataset has not been loaded or the
                column does not exist.
        """
        self._validate_column(column)
        return self._filter_dataframe(self._dataframe[column] == value)

    def filter_greater_than(
        self, column: str, value: Union[int, float]
    ) -> pd.DataFrame:
        """
        Filter rows where a numeric column is greater than a given
        value.

        Args:
            column: The column name to filter on.
            value: The threshold value.

        Returns:
            A pandas DataFrame containing only the matching rows.

        Raises:
            SearchToolError: If the dataset has not been loaded, the
                column does not exist, or the column is not numeric.
        """
        self._validate_numeric_column(column)
        return self._filter_dataframe(self._dataframe[column] > value)

    def filter_less_than(
        self, column: str, value: Union[int, float]
    ) -> pd.DataFrame:
        """
        Filter rows where a numeric column is less than a given value.

        Args:
            column: The column name to filter on.
            value: The threshold value.

        Returns:
            A pandas DataFrame containing only the matching rows.

        Raises:
            SearchToolError: If the dataset has not been loaded, the
                column does not exist, or the column is not numeric.
        """
        self._validate_numeric_column(column)
        return self._filter_dataframe(self._dataframe[column] < value)

    def filter_between(
        self,
        column: str,
        minimum: Union[int, float],
        maximum: Union[int, float],
    ) -> pd.DataFrame:
        """
        Filter rows where a numeric column falls within an inclusive
        range.

        Args:
            column: The column name to filter on.
            minimum: The inclusive lower bound.
            maximum: The inclusive upper bound.

        Returns:
            A pandas DataFrame containing only the matching rows.

        Raises:
            SearchToolError: If the dataset has not been loaded, the
                column does not exist, the column is not numeric, or
                minimum is greater than maximum.
        """
        self._validate_numeric_column(column)

        if minimum > maximum:
            raise SearchToolError(
                f"SearchTool: minimum ({minimum}) cannot be greater "
                f"than maximum ({maximum})."
            )

        condition = self._dataframe[column].between(minimum, maximum)
        return self._filter_dataframe(condition)

    # ------------------------------------------------------------------
    # Public API — lookup and metadata
    # ------------------------------------------------------------------

    def get_unique_values(self, column: str) -> Dict[str, object]:
        """
        Retrieve the distinct values present in a column.

        Args:
            column: The column name to inspect.

        Returns:
            A dictionary with a "unique_values" key mapping to a list
            of distinct values.

        Raises:
            SearchToolError: If the dataset has not been loaded or the
                column does not exist.
        """
        self._validate_column(column)

        unique_values = self._dataframe[column].dropna().unique().tolist()

        return {"unique_values": unique_values}

    def get_available_columns(self) -> List[str]:
        """
        List the column names available in the loaded dataset.

        Returns:
            A list of column names.

        Raises:
            SearchToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return list(self._dataframe.columns)

    def get_row_count(self) -> int:
        """
        Retrieve the total number of rows in the loaded dataset.

        Returns:
            The number of rows.

        Raises:
            SearchToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return int(len(self._dataframe))

    def export_search_summary(self) -> Dict[str, object]:
        """
        Produce a structured summary of the searchable dataset,
        suitable for consumption by future agents and tools.

        Returns:
            A dictionary containing the available columns, row count,
            and column data types.

        Raises:
            SearchToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            "available_columns": self.get_available_columns(),
            "row_count": self.get_row_count(),
            "column_types": {
                column: str(dtype)
                for column, dtype in self._dataframe.dtypes.items()
            },
        }

    # ------------------------------------------------------------------
    # Private helpers — validation
    # ------------------------------------------------------------------

    def _validate_loaded(self) -> None:
        """
        Ensure a dataset has been loaded and is not empty.

        Raises:
            SearchToolError: If no dataset has been loaded, or the
                loaded dataset is empty.
        """
        if self._dataframe is None:
            raise SearchToolError(
                "SearchTool: no dataset has been loaded. Call "
                "load_dataset() first."
            )

        if self._dataframe.empty:
            raise SearchToolError("SearchTool: loaded dataset is empty.")

    def _validate_column(self, column: str) -> None:
        """
        Ensure a column exists in the loaded dataset.

        Args:
            column: The column name to validate.

        Raises:
            SearchToolError: If the dataset has not been loaded or the
                column does not exist.
        """
        self._validate_loaded()

        if column not in self._dataframe.columns:
            raise SearchToolError(
                f"SearchTool: column '{column}' does not exist."
            )

    def _validate_numeric_column(self, column: str) -> None:
        """
        Ensure a column exists and contains numeric data.

        Args:
            column: The column name to validate.

        Raises:
            SearchToolError: If the column does not exist or is not
                numeric.
        """
        self._validate_column(column)

        if not pd.api.types.is_numeric_dtype(self._dataframe[column]):
            raise SearchToolError(
                f"SearchTool: column '{column}' is not numeric."
            )

    def _validate_search_value(self, value: str, label: str) -> None:
        """
        Ensure a search value is a non-empty string.

        Args:
            value: The value to validate.
            label: A human-readable name for the parameter, used in
                error messages.

        Raises:
            SearchToolError: If value is empty or not a usable string.
        """
        if not value or not str(value).strip():
            raise SearchToolError(
                f"SearchTool: {label} must not be empty."
            )

    # ------------------------------------------------------------------
    # Private helpers — search and filtering
    # ------------------------------------------------------------------

    def _find_matching_columns(self, keyword: str) -> List[str]:
        """
        Identify column names containing a given keyword
        (case-insensitive, partial match).

        Args:
            keyword: The keyword to search for within column names.

        Returns:
            A list of matching column names, in their original order.
        """
        normalized_keyword = keyword.strip().lower()

        return [
            column
            for column in self._dataframe.columns
            if normalized_keyword in column.strip().lower()
        ]

    def _filter_dataframe(self, condition: pd.Series) -> pd.DataFrame:
        """
        Apply a boolean condition to the loaded dataframe and return
        the resulting subset, without modifying the original data.

        Args:
            condition: A boolean pandas Series aligned with the loaded
                dataframe's index.

        Returns:
            A pandas DataFrame containing only the rows where the
            condition is True.
        """
        return self._dataframe[condition].copy()

    def _build_search_result(self, matches: pd.DataFrame) -> Dict[str, object]:
        """
        Build a structured search result dictionary from a matching
        DataFrame.

        Args:
            matches: The DataFrame containing matched rows.

        Returns:
            A dictionary with "matches_found" and "matching_rows" keys,
            where "matching_rows" is a list of matching records as
            dictionaries.
        """
        return {
            "matches_found": int(len(matches)),
            "matching_rows": matches.to_dict(orient="records"),
        }