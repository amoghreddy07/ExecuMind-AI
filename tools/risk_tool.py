"""
tools/risk_tool.py

RiskTool: enterprise data quality and risk detection layer for
ExecuMind AI.

RiskTool extracts objective risk indicators from business datasets,
such as missing values, duplicate records, null percentages, numeric
outliers, and data quality scores. It performs no AI reasoning, no
business or financial risk assessment, and never communicates with
Gemini or generates reports. Its output provides structured data
quality and risk indicators that RiskAgent can use during executive
analysis. All dataset loading goes through CSVLoader; this module
never reads CSV files directly.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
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


class RiskToolError(Exception):
    """Raised when dataset risk indicators cannot be loaded, validated,
    or computed."""


# Threshold, expressed as a fraction, above which a column's null
# percentage or outlier percentage marks it as "high risk" from a data
# quality perspective.
HIGH_RISK_NULL_THRESHOLD: float = 0.20
HIGH_RISK_OUTLIER_THRESHOLD: float = 0.10

# Multiplier applied to the interquartile range (IQR) when detecting
# outliers using the standard IQR method.
IQR_MULTIPLIER: float = 1.5


class RiskTool:
    """
    Reusable enterprise data quality and risk detection utility.

    RiskTool loads a dataset via CSVLoader and exposes methods that
    return objective, structured data quality and risk indicators:
    missing values, duplicate records, null percentages, numeric
    outliers, column statistics, and an overall data quality score. It
    performs no interpretation, no business risk assessment, and no
    recommendations.
    """

    def __init__(self, loader: Optional[CSVLoader] = None) -> None:
        """
        Initialize the RiskTool.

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
        risk calculations.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The loaded pandas DataFrame.

        Raises:
            RiskToolError: If the dataset cannot be loaded.
        """
        try:
            self._dataframe = self._loader.load_csv(filepath)
        except CSVLoaderError as exc:
            raise RiskToolError(f"RiskTool: failed to load dataset: {exc}") from exc

        self._filepath = filepath
        logger.info("RiskTool: dataset loaded from %s", filepath)

        return self._dataframe

    def validate_dataset(self) -> None:
        """
        Validate that a dataset has been loaded and is usable.

        Raises:
            RiskToolError: If no dataset has been loaded or the
                dataset is empty.
        """
        self._validate_loaded()

    # ------------------------------------------------------------------
    # Public API — risk calculations
    # ------------------------------------------------------------------

    def get_risk_summary(self) -> Dict[str, object]:
        """
        Compute a consolidated data quality and risk summary.

        Returns:
            A dictionary containing the data quality score, missing
            values, duplicate records, outliers, and high risk
            columns.

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            "data_quality_score": self.get_data_quality_score(),
            "missing_values": self.get_missing_values(),
            "duplicates": self.get_duplicate_records(),
            "outliers": self.get_numeric_outliers(),
            "high_risk_columns": self.get_high_risk_columns(),
        }

    def get_missing_values(self) -> Dict[str, int]:
        """
        Count missing (null) values per column in the dataset.

        Returns:
            A dictionary mapping column name to the count of missing
            values.

        Raises:
            RiskToolError: If the dataset has not been loaded.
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
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return int(self._dataframe.duplicated().sum())

    def get_data_quality_score(self) -> float:
        """
        Calculate an overall data quality score for the dataset.

        The score is derived from dataset completeness (missing
        values), the proportion of duplicate rows, and the proportion
        of detected numeric outliers, combined into a single score
        between 0 and 100, where 100 represents the highest observed
        quality.

        Returns:
            The data quality score, expressed on a 0-100 scale.

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return self._calculate_quality_score()

    def get_numeric_outliers(self) -> Dict[str, Dict[str, object]]:
        """
        Detect numeric outliers in every numeric column using the IQR
        method.

        Returns:
            A dictionary mapping each numeric column name to a
            dictionary containing "outlier_count" and
            "outlier_percentage". Returns an empty dictionary if no
            numeric columns are present.

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return self._detect_outliers()

    def get_null_percentage(self) -> Dict[str, float]:
        """
        Calculate the percentage of missing values per column.

        Returns:
            A dictionary mapping column name to its null percentage
            (0-100 scale).

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return self._calculate_null_percentage()

    def get_column_statistics(self) -> Dict[str, object]:
        """
        Compute descriptive statistics for all numeric columns in the
        dataset.

        Returns:
            A dictionary representation of pandas' describe() output
            for numeric columns, keyed by column name.

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        numeric_dataframe = self._dataframe.select_dtypes(include="number")

        if numeric_dataframe.empty:
            return {}

        return numeric_dataframe.describe().to_dict()

    def get_high_risk_columns(self) -> List[str]:
        """
        Identify columns considered high risk from a data quality
        perspective, based on high null percentage or high outlier
        percentage.

        Returns:
            A list of column names flagged as high risk.

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return self._find_high_risk_columns()

    def get_available_columns(self) -> List[str]:
        """
        List the column names available in the loaded dataset.

        Returns:
            A list of column names.

        Raises:
            RiskToolError: If the dataset has not been loaded.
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
            RiskToolError: If the dataset has not been loaded.
        """
        return self.get_column_statistics()

    def export_summary(self) -> Dict[str, object]:
        """
        Produce a complete, structured export of all data quality and
        risk facts computed by this tool, suitable for consumption by
        RiskAgent.

        Returns:
            A dictionary combining the risk summary, null percentages,
            available columns, and dataset statistics.

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        return {
            "risk_summary": self.get_risk_summary(),
            "null_percentage": self.get_null_percentage(),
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
            RiskToolError: If no dataset has been loaded, or the
                loaded dataset is empty.
        """
        if self._dataframe is None:
            raise RiskToolError(
                "RiskTool: no dataset has been loaded. Call "
                "load_dataset() first."
            )

        if self._dataframe.empty:
            raise RiskToolError("RiskTool: loaded dataset is empty.")

    def _validate_numeric_column(self, column: str) -> None:
        """
        Ensure a column exists and contains numeric data.

        Args:
            column: The column name to validate.

        Raises:
            RiskToolError: If the column does not exist or is not
                numeric.
        """
        if column not in self._dataframe.columns:
            raise RiskToolError(
                f"RiskTool: required column '{column}' is missing."
            )

        if not pd.api.types.is_numeric_dtype(self._dataframe[column]):
            raise RiskToolError(
                f"RiskTool: column '{column}' contains invalid numeric "
                "data."
            )

    # ------------------------------------------------------------------
    # Private helpers — column discovery
    # ------------------------------------------------------------------

    def _find_numeric_columns(self) -> List[str]:
        """
        Identify all numeric columns in the loaded dataset.

        Returns:
            A list of column names with numeric dtypes.

        Raises:
            RiskToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return list(self._dataframe.select_dtypes(include="number").columns)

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

    def _calculate_null_percentage(self) -> Dict[str, float]:
        """
        Calculate the percentage of missing values for every column.

        Returns:
            A dictionary mapping column name to its null percentage
            (0-100 scale).
        """
        total_rows = len(self._dataframe)

        if total_rows == 0:
            return {column: 0.0 for column in self._dataframe.columns}

        return {
            column: float(count) / total_rows * 100
            for column, count in self._dataframe.isnull().sum().items()
        }

    def _detect_outliers(self) -> Dict[str, Dict[str, object]]:
        """
        Detect outliers in every numeric column using the IQR method.

        A value is considered an outlier if it falls below
        Q1 - (IQR_MULTIPLIER * IQR) or above Q3 + (IQR_MULTIPLIER * IQR).

        Returns:
            A dictionary mapping each numeric column name to a
            dictionary containing "outlier_count" and
            "outlier_percentage".
        """
        outliers: Dict[str, Dict[str, object]] = {}
        total_rows = len(self._dataframe)

        for column in self._find_numeric_columns():
            series = self._dataframe[column].dropna()

            if series.empty or total_rows == 0:
                outliers[column] = {"outlier_count": 0, "outlier_percentage": 0.0}
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            lower_bound = q1 - (IQR_MULTIPLIER * iqr)
            upper_bound = q3 + (IQR_MULTIPLIER * iqr)

            outlier_mask = (series < lower_bound) | (series > upper_bound)
            outlier_count = int(outlier_mask.sum())

            outliers[column] = {
                "outlier_count": outlier_count,
                "outlier_percentage": (outlier_count / total_rows) * 100,
            }

        return outliers

    def _calculate_quality_score(self) -> float:
        """
        Combine dataset completeness, duplicate proportion, and
        outlier proportion into a single 0-100 data quality score.

        The score starts at 100 and is reduced proportionally by the
        overall null percentage, the duplicate row percentage, and the
        average outlier percentage across numeric columns.

        Returns:
            The computed data quality score, clamped to the range
            [0, 100].
        """
        total_rows = len(self._dataframe)
        total_cells = self._dataframe.size

        if total_rows == 0 or total_cells == 0:
            return 0.0

        overall_null_percentage = (
            self._dataframe.isnull().sum().sum() / total_cells
        ) * 100

        duplicate_percentage = (
            self._dataframe.duplicated().sum() / total_rows
        ) * 100

        outlier_data = self._detect_outliers()
        outlier_percentages = [
            entry["outlier_percentage"] for entry in outlier_data.values()
        ]
        average_outlier_percentage = (
            float(np.mean(outlier_percentages)) if outlier_percentages else 0.0
        )

        penalty = (
            overall_null_percentage
            + duplicate_percentage
            + average_outlier_percentage
        )

        score = max(0.0, 100.0 - penalty)
        return round(score, 2)

    def _find_high_risk_columns(self) -> List[str]:
        """
        Identify columns whose null percentage or outlier percentage
        exceeds the defined high-risk thresholds.

        Returns:
            A list of column names flagged as high risk.
        """
        high_risk_columns: List[str] = []

        null_percentages = self._calculate_null_percentage()
        outlier_data = self._detect_outliers()

        for column in self._dataframe.columns:
            null_percentage = null_percentages.get(column, 0.0)

            if null_percentage / 100 >= HIGH_RISK_NULL_THRESHOLD:
                high_risk_columns.append(column)
                continue

            outlier_info = outlier_data.get(column)

            if (
                outlier_info is not None
                and outlier_info["outlier_percentage"] / 100
                >= HIGH_RISK_OUTLIER_THRESHOLD
            ):
                high_risk_columns.append(column)

        return high_risk_columns