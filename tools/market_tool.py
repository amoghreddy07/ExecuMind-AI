"""
tools/market_tool.py

MarketTool: market intelligence data processing layer for ExecuMind AI.

MarketTool extracts objective market intelligence from business
datasets. It performs no AI reasoning, no executive decision making,
and never communicates with Gemini or generates reports. Its output
provides structured market information that MarketAgent can use during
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


class MarketToolError(Exception):
    """Raised when market data cannot be loaded, validated, or
    processed."""


# Candidate column name variations for each recognized market concept,
# in order of preference. Column matching is case-insensitive and
# ignores surrounding whitespace.
COMPETITOR_COLUMN_CANDIDATES: List[str] = [
    "competitor",
    "company",
    "brand",
    "competitor name",
    "company name",
]

MARKET_SHARE_COLUMN_CANDIDATES: List[str] = [
    "market share",
    "share",
    "market_share",
]

INDUSTRY_COLUMN_CANDIDATES: List[str] = [
    "industry",
    "sector",
]

GROWTH_COLUMN_CANDIDATES: List[str] = [
    "growth",
    "market growth",
    "industry growth",
    "growth rate",
]

REVENUE_COLUMN_CANDIDATES: List[str] = [
    "revenue",
    "sales",
    "total revenue",
    "total sales",
]

REGION_COLUMN_CANDIDATES: List[str] = [
    "region",
    "country",
]

PERIOD_COLUMN_CANDIDATES: List[str] = [
    "date",
    "period",
    "month",
    "year",
    "quarter",
]


class MarketTool:
    """
    Reusable market intelligence data processing utility.

    MarketTool loads a dataset via CSVLoader, intelligently detects
    common market-related columns (competitor, market share, industry,
    growth, revenue, region), and exposes methods that return
    objective, structured market facts and statistics. It performs no
    interpretation, no recommendations, and no report generation.
    """

    def __init__(self, loader: Optional[CSVLoader] = None) -> None:
        """
        Initialize the MarketTool.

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
        market calculations.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The loaded pandas DataFrame.

        Raises:
            MarketToolError: If the dataset cannot be loaded.
        """
        try:
            self._dataframe = self._loader.load_csv(filepath)
        except CSVLoaderError as exc:
            raise MarketToolError(f"MarketTool: failed to load dataset: {exc}") from exc

        self._filepath = filepath
        logger.info("MarketTool: dataset loaded from %s", filepath)

        return self._dataframe

    def validate_dataset(self) -> None:
        """
        Validate that a dataset has been loaded and is usable.

        Raises:
            MarketToolError: If no dataset has been loaded or the
                dataset is empty.
        """
        self._validate_loaded()

    # ------------------------------------------------------------------
    # Public API — market calculations
    # ------------------------------------------------------------------

    def get_market_summary(self) -> Dict[str, object]:
        """
        Compute a consolidated market summary combining the core market
        metrics.

        Returns:
            A dictionary containing market share, market growth, top
            competitors, competitor count, missing values, and
            duplicate record counts.

        Raises:
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            "market_share": self.get_market_share(),
            "growth": self.get_market_growth(),
            "top_competitors": self.get_top_competitors(),
            "competitor_count": self.get_competitor_count(),
            "missing_values": self.get_missing_values(),
            "duplicates": self.get_duplicate_records(),
        }

    def get_competitor_summary(self) -> Dict[str, object]:
        """
        Compute a summary of competitor-related information.

        Returns:
            A dictionary containing the competitor count, top
            competitors, and average market share.

        Raises:
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        share_column = self._find_column(MARKET_SHARE_COLUMN_CANDIDATES)

        return {
            "competitor_count": self.get_competitor_count(),
            "top_competitors": self.get_top_competitors(),
            "average_market_share": self._safe_average(share_column),
        }

    def get_market_share(self) -> Dict[str, Optional[float]]:
        """
        Calculate total and average market share across the dataset.

        Returns:
            A dictionary with "total_market_share" and
            "average_market_share" keys. Values are None if no market
            share column could be identified.

        Raises:
            MarketToolError: If the dataset has not been loaded.
        """
        column = self._find_column(MARKET_SHARE_COLUMN_CANDIDATES)

        return {
            "total_market_share": self._safe_sum(column),
            "average_market_share": self._safe_average(column),
        }

    def get_market_growth(self) -> Dict[str, Optional[float]]:
        """
        Calculate period-over-period growth metrics for market growth
        and revenue, when sufficient historical data exists.

        Growth is calculated by ordering rows using a detected period
        column (date/period/month/year/quarter) if available, or by
        row order otherwise, and comparing the first and last values.

        Returns:
            A dictionary with "growth_percent" and
            "revenue_growth_percent" keys. Values are None when growth
            cannot be determined.

        Raises:
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        dataframe = self._ordered_by_period()

        growth_column = self._find_column(GROWTH_COLUMN_CANDIDATES)
        revenue_column = self._find_column(REVENUE_COLUMN_CANDIDATES)

        return {
            "growth_percent": self._calculate_growth(dataframe, growth_column),
            "revenue_growth_percent": self._calculate_growth(dataframe, revenue_column),
        }

    def get_market_trends(self) -> Dict[str, object]:
        """
        Summarize market trend indicators, including industry/sector
        distribution and regional distribution, when available.

        Returns:
            A dictionary with "industry_distribution" and
            "regional_distribution" keys, each mapping category names
            to record counts. Keys map to an empty dictionary when the
            corresponding column cannot be identified.

        Raises:
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        industry_column = self._find_column(INDUSTRY_COLUMN_CANDIDATES)
        region_column = self._find_column(REGION_COLUMN_CANDIDATES)

        return {
            "industry_distribution": self._value_counts(industry_column),
            "regional_distribution": self._value_counts(region_column),
        }

    def get_top_competitors(self, top_n: int = 5) -> List[Dict[str, object]]:
        """
        Identify the top competitors ranked by market share (or by
        revenue if no market share column is available).

        Args:
            top_n: The number of top competitors to return. Defaults
                to 5.

        Returns:
            A list of dictionaries, each containing the competitor
            name and its ranking metric value, ordered from highest to
            lowest. Returns an empty list if a competitor column
            cannot be identified.

        Raises:
            MarketToolError: If the dataset has not been loaded or
                `top_n` is negative.
        """
        self._validate_loaded()

        if top_n < 0:
            raise MarketToolError(
                f"MarketTool: top_n must be non-negative, got {top_n}."
            )

        competitor_column = self._find_column(COMPETITOR_COLUMN_CANDIDATES)

        if competitor_column is None:
            return []

        ranking_column = self._find_column(MARKET_SHARE_COLUMN_CANDIDATES)

        if ranking_column is None:
            ranking_column = self._find_column(REVENUE_COLUMN_CANDIDATES)

        if ranking_column is None:
            return []

        self._validate_numeric_column(ranking_column)

        ranked = (
            self._dataframe[[competitor_column, ranking_column]]
            .dropna()
            .sort_values(by=ranking_column, ascending=False)
            .head(top_n)
        )

        return [
            {"competitor": row[competitor_column], "value": float(row[ranking_column])}
            for _, row in ranked.iterrows()
        ]

    def get_competitor_count(self) -> Optional[int]:
        """
        Count the number of distinct competitors in the dataset.

        Returns:
            The number of unique competitor names, or None if no
            competitor column could be identified.

        Raises:
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        column = self._find_column(COMPETITOR_COLUMN_CANDIDATES)

        if column is None:
            return None

        return int(self._dataframe[column].nunique(dropna=True))

    def get_missing_values(self) -> Dict[str, int]:
        """
        Count missing (null) values per column in the dataset.

        Returns:
            A dictionary mapping column name to the count of missing
            values.

        Raises:
            MarketToolError: If the dataset has not been loaded.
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
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return int(self._dataframe.duplicated().sum())

    def get_available_columns(self) -> List[str]:
        """
        List the column names available in the loaded dataset.

        Returns:
            A list of column names.

        Raises:
            MarketToolError: If the dataset has not been loaded.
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
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        numeric_dataframe = self._dataframe.select_dtypes(include="number")

        if numeric_dataframe.empty:
            return {}

        return numeric_dataframe.describe().to_dict()

    def export_summary(self) -> Dict[str, object]:
        """
        Produce a complete, structured export of all market facts
        computed by this tool, suitable for consumption by
        MarketAgent.

        Returns:
            A dictionary combining the market summary, market trends,
            available columns, and dataset statistics.

        Raises:
            MarketToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            "market_summary": self.get_market_summary(),
            "market_trends": self.get_market_trends(),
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
            MarketToolError: If no dataset has been loaded, or the
                loaded dataset is empty.
        """
        if self._dataframe is None:
            raise MarketToolError(
                "MarketTool: no dataset has been loaded. Call "
                "load_dataset() first."
            )

        if self._dataframe.empty:
            raise MarketToolError("MarketTool: loaded dataset is empty.")

    def _validate_numeric_column(self, column: str) -> None:
        """
        Ensure a column exists and contains numeric data.

        Args:
            column: The column name to validate.

        Raises:
            MarketToolError: If the column does not exist or is not
                numeric.
        """
        if column not in self._dataframe.columns:
            raise MarketToolError(
                f"MarketTool: required column '{column}' is missing."
            )

        if not pd.api.types.is_numeric_dtype(self._dataframe[column]):
            raise MarketToolError(
                f"MarketTool: column '{column}' contains invalid "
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
            MarketToolError: If the dataset has not been loaded.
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

    def _value_counts(self, column: Optional[str]) -> Dict[str, int]:
        """
        Compute record counts grouped by distinct values in a column.

        Args:
            column: The column name to group by, or None if no
                matching column was found.

        Returns:
            A dictionary mapping each distinct value to its record
            count. Returns an empty dictionary if the column is
            unavailable.
        """
        if column is None:
            return {}

        counts = self._dataframe[column].value_counts(dropna=True)
        return {str(key): int(value) for key, value in counts.items()}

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