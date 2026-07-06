"""
tools/finance_tool.py

FinanceTool: financial data processing layer for ExecuMind AI.

FinanceTool extracts objective financial facts from business datasets.
It performs no AI reasoning, no executive decision making, and never
communicates with Gemini or generates reports. Its output provides
structured financial information that FinanceAgent can use during
executive analysis. All dataset loading goes through CSVLoader; this
module never reads CSV files directly.
"""

import logging
from typing import Dict, List, Optional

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


class FinanceToolError(Exception):
    """Raised when financial data cannot be loaded, validated, or
    processed."""


# Candidate column name variations for each recognized financial
# concept, in order of preference. Column matching is case-insensitive
# and ignores surrounding whitespace.
REVENUE_COLUMN_CANDIDATES: List[str] = [
    "revenue",
    "total revenue",
    "sales",
    "total sales",
    "income",
    "gross revenue",
]

PROFIT_COLUMN_CANDIDATES: List[str] = [
    "profit",
    "net profit",
    "net income",
    "total profit",
]

EXPENSE_COLUMN_CANDIDATES: List[str] = [
    "expenses",
    "total expenses",
    "cost",
    "costs",
    "operating cost",
    "operating costs",
    "expenditure",
]

PERIOD_COLUMN_CANDIDATES: List[str] = [
    "date",
    "period",
    "month",
    "year",
    "quarter",
]


class FinanceTool:
    """
    Reusable financial data processing utility.

    FinanceTool loads a dataset via CSVLoader, intelligently detects
    common financial columns (revenue, profit, expenses), and exposes
    methods that return objective, structured financial facts and
    statistics. It performs no interpretation, no recommendations, and
    no report generation.
    """

    def __init__(self, loader: Optional[CSVLoader] = None) -> None:
        """
        Initialize the FinanceTool.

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
        financial calculations.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The loaded pandas DataFrame.

        Raises:
            FinanceToolError: If the dataset cannot be loaded.
        """
        try:
            self._dataframe = self._loader.load_csv(filepath)
        except CSVLoaderError as exc:
            raise FinanceToolError(f"FinanceTool: failed to load dataset: {exc}") from exc

        self._filepath = filepath
        logger.info("FinanceTool: dataset loaded from %s", filepath)

        return self._dataframe

    def validate_dataset(self) -> None:
        """
        Validate that a dataset has been loaded and is usable.

        Raises:
            FinanceToolError: If no dataset has been loaded or the
                dataset is empty.
        """
        self._validate_loaded()

    # ------------------------------------------------------------------
    # Public API — financial calculations
    # ------------------------------------------------------------------

    def get_financial_summary(self) -> Dict[str, object]:
        """
        Compute a consolidated financial summary combining the core
        financial metrics.

        Returns:
            A dictionary containing total revenue, total expenses,
            total profit, average revenue, average profit, profit
            margin, missing values, and duplicate record counts.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            "total_revenue": self.get_total_revenue(),
            "total_expenses": self.get_total_expenses(),
            "total_profit": self.get_total_profit(),
            "average_revenue": self.get_average_revenue(),
            "average_profit": self.get_average_profit(),
            "profit_margin": self.get_profit_margin(),
            "missing_values": self.get_missing_values(),
            "duplicates": self.get_duplicate_records(),
        }

    def get_total_revenue(self) -> Optional[float]:
        """
        Calculate the total revenue across the dataset.

        Returns:
            The summed revenue value, or None if no revenue column
            could be identified.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        column = self._find_column(REVENUE_COLUMN_CANDIDATES)
        return self._safe_sum(column)

    def get_total_expenses(self) -> Optional[float]:
        """
        Calculate the total expenses across the dataset.

        Returns:
            The summed expense value, or None if no expense column
            could be identified.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        column = self._find_column(EXPENSE_COLUMN_CANDIDATES)
        return self._safe_sum(column)

    def get_total_profit(self) -> Optional[float]:
        """
        Calculate the total profit across the dataset.

        If an explicit profit column exists, it is summed directly.
        Otherwise, profit is derived as total revenue minus total
        expenses when both are available.

        Returns:
            The total profit value, or None if it cannot be determined.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        profit_column = self._find_column(PROFIT_COLUMN_CANDIDATES)

        if profit_column is not None:
            return self._safe_sum(profit_column)

        total_revenue = self.get_total_revenue()
        total_expenses = self.get_total_expenses()

        if total_revenue is None or total_expenses is None:
            return None

        return total_revenue - total_expenses

    def get_average_revenue(self) -> Optional[float]:
        """
        Calculate the average revenue per record.

        Returns:
            The mean revenue value, or None if no revenue column could
            be identified.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        column = self._find_column(REVENUE_COLUMN_CANDIDATES)
        return self._safe_average(column)

    def get_average_profit(self) -> Optional[float]:
        """
        Calculate the average profit per record.

        If an explicit profit column exists, its mean is used.
        Otherwise, average profit is derived from average revenue minus
        average expenses when both are available.

        Returns:
            The mean profit value, or None if it cannot be determined.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        profit_column = self._find_column(PROFIT_COLUMN_CANDIDATES)

        if profit_column is not None:
            return self._safe_average(profit_column)

        average_revenue = self.get_average_revenue()
        average_expenses = self._safe_average(
            self._find_column(EXPENSE_COLUMN_CANDIDATES)
        )

        if average_revenue is None or average_expenses is None:
            return None

        return average_revenue - average_expenses

    def get_profit_margin(self) -> Optional[float]:
        """
        Calculate the overall profit margin as total profit divided by
        total revenue.

        Returns:
            The profit margin as a decimal fraction (e.g. 0.25 for
            25%), or None if it cannot be computed.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        total_revenue = self.get_total_revenue()
        total_profit = self.get_total_profit()

        if not total_revenue or total_profit is None:
            return None

        return total_profit / total_revenue

    def get_growth_metrics(self) -> Dict[str, Optional[float]]:
        """
        Calculate period-over-period growth metrics for revenue and
        profit, when sufficient historical data exists.

        Growth is calculated by ordering rows using a detected period
        column (date/period/month/year/quarter) if available, or by
        row order otherwise, and comparing the first and last values.

        Returns:
            A dictionary with "revenue_growth_percent" and
            "profit_growth_percent" keys. Values are None when growth
            cannot be determined.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        dataframe = self._ordered_by_period()

        revenue_column = self._find_column(REVENUE_COLUMN_CANDIDATES)
        profit_column = self._find_column(PROFIT_COLUMN_CANDIDATES)

        return {
            "revenue_growth_percent": self._calculate_growth(dataframe, revenue_column),
            "profit_growth_percent": self._calculate_growth(dataframe, profit_column),
        }

    def get_missing_values(self) -> Dict[str, int]:
        """
        Count missing (null) values per column in the dataset.

        Returns:
            A dictionary mapping column name to the count of missing
            values.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            column: int(count)
            for column, count in self._dataframe.isnull().sum().items()
        }

    def get_duplicate_records(self) -> int:
        """
        Count the number of fully duplicated rows in the dataset.

        Returns:
            The number of duplicate rows.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return int(self._dataframe.duplicated().sum())

    def get_available_columns(self) -> List[str]:
        """
        List the column names available in the loaded dataset.

        Returns:
            A list of column names.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return list(self._dataframe.columns)

    def get_dataset_statistics(self) -> Dict[str, object]:
        """
        Compute descriptive statistics for all numeric columns in the
        dataset.

        Returns:
            A dictionary representation of pandas' describe() output
            for numeric columns, keyed by column name.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        numeric_dataframe = self._dataframe.select_dtypes(include="number")

        if numeric_dataframe.empty:
            return {}

        return numeric_dataframe.describe().to_dict()

    def export_summary(self) -> Dict[str, object]:
        """
        Produce a complete, structured export of all financial facts
        computed by this tool, suitable for consumption by
        FinanceAgent.

        Returns:
            A dictionary combining the financial summary, growth
            metrics, available columns, and dataset statistics.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            "financial_summary": self.get_financial_summary(),
            "growth_metrics": self.get_growth_metrics(),
            "available_columns": self.get_available_columns(),
            "dataset_statistics": self.get_dataset_statistics(),
        }

    # ------------------------------------------------------------------
    # Private helpers — validation
    # ------------------------------------------------------------------

    def _validate_loaded(self) -> None:
        """
        Ensure a dataset has been loaded and is not empty.

        Raises:
            FinanceToolError: If no dataset has been loaded, or the
                loaded dataset is empty.
        """
        if self._dataframe is None:
            raise FinanceToolError(
                "FinanceTool: no dataset has been loaded. Call "
                "load_dataset() first."
            )

        if self._dataframe.empty:
            raise FinanceToolError("FinanceTool: loaded dataset is empty.")

    def _validate_numeric_column(self, column: str) -> None:
        """
        Ensure a column exists and contains numeric data.

        Args:
            column: The column name to validate.

        Raises:
            FinanceToolError: If the column does not exist or is not
                numeric.
        """
        if column not in self._dataframe.columns:
            raise FinanceToolError(
                f"FinanceTool: required column '{column}' is missing."
            )

        if not pd.api.types.is_numeric_dtype(self._dataframe[column]):
            raise FinanceToolError(
                f"FinanceTool: column '{column}' contains invalid "
                "numeric data."
            )

    # ------------------------------------------------------------------
    # Private helpers — column detection
    # ------------------------------------------------------------------

    def _find_column(self, candidates: List[str]) -> Optional[str]:
        """
        Identify the best-matching column in the loaded dataset from a
        list of candidate names.

        Matching is case-insensitive and ignores surrounding
        whitespace. Candidates are checked in order of preference, and
        the first match found in the dataset is returned.

        Args:
            candidates: An ordered list of candidate column name
                variations.

        Returns:
            The actual column name from the dataset if a match is
            found, otherwise None.

        Raises:
            FinanceToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        normalized_columns = {
            column.strip().lower(): column for column in self._dataframe.columns
        }

        for candidate in candidates:
            match = normalized_columns.get(candidate.strip().lower())
            if match is not None:
                return match

        return None

    # ------------------------------------------------------------------
    # Private helpers — calculations
    # ------------------------------------------------------------------

    def _safe_sum(self, column: Optional[str]) -> Optional[float]:
        """
        Safely compute the sum of a numeric column.

        Args:
            column: The column name to sum, or None if no matching
                column was found.

        Returns:
            The summed value, or None if the column is unavailable or
            invalid.
        """
        if column is None:
            return None

        self._validate_numeric_column(column)
        return float(self._dataframe[column].sum())

    def _safe_average(self, column: Optional[str]) -> Optional[float]:
        """
        Safely compute the mean of a numeric column.

        Args:
            column: The column name to average, or None if no matching
                column was found.

        Returns:
            The mean value, or None if the column is unavailable or
            invalid.
        """
        if column is None:
            return None

        self._validate_numeric_column(column)
        return float(self._dataframe[column].mean())

    def _calculate_growth(
        self, dataframe: pd.DataFrame, column: Optional[str]
    ) -> Optional[float]:
        """
        Calculate the percentage growth of a numeric column between
        its first and last values in the given (ordered) dataframe.

        Args:
            dataframe: The dataframe to compute growth over, expected
                to be pre-ordered chronologically when possible.
            column: The column name to measure growth for, or None if
                no matching column was found.

        Returns:
            The growth percentage (e.g. 12.5 for 12.5% growth), or None
            if growth cannot be computed (missing column, insufficient
            rows, or a zero starting value).
        """
        if column is None or column not in dataframe.columns:
            return None

        if not pd.api.types.is_numeric_dtype(dataframe[column]):
            return None

        series = dataframe[column].dropna()

        if len(series) < 2:
            return None

        start_value = float(series.iloc[0])
        end_value = float(series.iloc[-1])

        if start_value == 0:
            return None

        return ((end_value - start_value) / abs(start_value)) * 100

    def _ordered_by_period(self) -> pd.DataFrame:
        """
        Return the dataset ordered by a detected period column
        (date/period/month/year/quarter), falling back to the original
        row order if no such column is found or it cannot be parsed.

        Returns:
            A pandas DataFrame ordered chronologically when possible.
        """
        period_column = self._find_column(PERIOD_COLUMN_CANDIDATES)

        if period_column is None:
            return self._dataframe

        try:
            parsed_dates = pd.to_datetime(
                self._dataframe[period_column], errors="raise"
            )
            return self._dataframe.assign(**{period_column: parsed_dates}).sort_values(
                by=period_column
            )
        except (ValueError, TypeError):
            return self._dataframe.sort_values(by=period_column)