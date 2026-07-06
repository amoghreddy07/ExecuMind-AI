"""
tools/sentiment_tool.py

SentimentTool: sentiment analysis processing layer for ExecuMind AI.

SentimentTool extracts objective sentiment facts from textual business
data. It performs no AI reasoning, no executive decision making, and
never communicates with Gemini or generates reports. Its output
provides structured sentiment information that CustomerAgent can use
during executive analysis. All dataset loading goes through
CSVLoader; this module never reads CSV files directly.
"""

import logging
from typing import Dict, List, Optional

import pandas as pd
from textblob import TextBlob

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


class SentimentToolError(Exception):
    """Raised when textual data cannot be loaded, validated, or
    processed for sentiment analysis."""


# Candidate column name variations for textual/review content, in
# order of preference. Column matching is case-insensitive and
# ignores surrounding whitespace.
TEXT_COLUMN_CANDIDATES: List[str] = [
    "review",
    "reviews",
    "comment",
    "comments",
    "feedback",
    "text",
    "customer feedback",
    "customer review",
    "description",
]

# Polarity thresholds used to classify a sentiment score into a label.
POSITIVE_THRESHOLD: float = 0.05
NEGATIVE_THRESHOLD: float = -0.05

SENTIMENT_LABEL_COLUMN: str = "_sentiment_label"
SENTIMENT_SCORE_COLUMN: str = "_sentiment_score"


class SentimentTool:
    """
    Reusable sentiment analysis processing utility.

    SentimentTool loads a dataset via CSVLoader, detects a textual
    column (or accepts an explicit one), and exposes methods that
    return objective, structured sentiment facts and statistics. It
    performs no interpretation, no recommendations, and no report
    generation.
    """

    def __init__(self, loader: Optional[CSVLoader] = None) -> None:
        """
        Initialize the SentimentTool.

        Args:
            loader: An optional CSVLoader instance to reuse. If not
                provided, a new CSVLoader is created internally.
        """
        self._loader: CSVLoader = loader or CSVLoader()
        self._filepath: Optional[str] = None
        self._dataframe: Optional[pd.DataFrame] = None
        self._analyzed_column: Optional[str] = None
        self._sentiment_dataframe: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API — loading and validation
    # ------------------------------------------------------------------

    def load_dataset(self, filepath: str) -> pd.DataFrame:
        """
        Load a dataset through CSVLoader and store it for subsequent
        sentiment calculations.

        Args:
            filepath: Path to the CSV file.

        Returns:
            The loaded pandas DataFrame.

        Raises:
            SentimentToolError: If the dataset cannot be loaded.
        """
        try:
            self._dataframe = self._loader.load_csv(filepath)
        except CSVLoaderError as exc:
            raise SentimentToolError(
                f"SentimentTool: failed to load dataset: {exc}"
            ) from exc

        self._filepath = filepath
        self._analyzed_column = None
        self._sentiment_dataframe = None
        logger.info("SentimentTool: dataset loaded from %s", filepath)

        return self._dataframe

    def validate_dataset(self) -> None:
        """
        Validate that a dataset has been loaded and is usable.

        Raises:
            SentimentToolError: If no dataset has been loaded or the
                dataset is empty.
        """
        self._validate_loaded()

    # ------------------------------------------------------------------
    # Public API — sentiment analysis
    # ------------------------------------------------------------------

    def analyze_sentiment(self, column: Optional[str] = None) -> pd.DataFrame:
        """
        Run sentiment analysis over a textual column of the dataset.

        Args:
            column: The name of the text column to analyze. If not
                provided, SentimentTool attempts to auto-detect a
                suitable textual column.

        Returns:
            A pandas DataFrame identical to the loaded dataset with
            two additional columns appended: the sentiment polarity
            score and the sentiment label (Positive/Negative/Neutral).

        Raises:
            SentimentToolError: If the dataset has not been loaded, the
                requested column does not exist, or the column contains
                no valid text.
        """
        self._validate_loaded()

        text_column = column or self._find_text_column()
        self._validate_text_column(text_column)

        scores = self._dataframe[text_column].apply(self._calculate_sentiment)
        labels = scores.apply(self._classify_sentiment)

        result = self._dataframe.copy()
        result[SENTIMENT_SCORE_COLUMN] = scores
        result[SENTIMENT_LABEL_COLUMN] = labels

        self._analyzed_column = text_column
        self._sentiment_dataframe = result

        logger.info(
            "SentimentTool: sentiment analysis complete on column '%s'",
            text_column,
        )

        return result

    def get_sentiment_summary(self) -> Dict[str, object]:
        """
        Compute a consolidated sentiment summary combining the core
        sentiment metrics.

        Returns:
            A dictionary containing average sentiment, sentiment
            distribution counts, and the analyzed column name.

        Raises:
            SentimentToolError: If sentiment analysis has not been run
                and no textual column can be found.
        """
        sentiment_dataframe = self._ensure_analyzed()

        return self._build_sentiment_summary(sentiment_dataframe)

    def get_sentiment_distribution(self) -> Dict[str, int]:
        """
        Count the number of records per sentiment label.

        Returns:
            A dictionary mapping "positive", "negative", and "neutral"
            to their respective record counts.

        Raises:
            SentimentToolError: If sentiment analysis has not been run
                and no textual column can be found.
        """
        sentiment_dataframe = self._ensure_analyzed()
        counts = sentiment_dataframe[SENTIMENT_LABEL_COLUMN].value_counts()

        return {
            "positive": int(counts.get("Positive", 0)),
            "negative": int(counts.get("Negative", 0)),
            "neutral": int(counts.get("Neutral", 0)),
        }

    def get_average_sentiment(self) -> Optional[float]:
        """
        Calculate the average sentiment polarity score across all
        analyzed records.

        Returns:
            The mean sentiment score, or None if no scores are
            available.

        Raises:
            SentimentToolError: If sentiment analysis has not been run
                and no textual column can be found.
        """
        sentiment_dataframe = self._ensure_analyzed()
        scores = sentiment_dataframe[SENTIMENT_SCORE_COLUMN].dropna()

        if scores.empty:
            return None

        return float(scores.mean())

    def get_positive_records(self) -> pd.DataFrame:
        """
        Retrieve all records classified as positive.

        Returns:
            A pandas DataFrame containing only positive records.

        Raises:
            SentimentToolError: If sentiment analysis has not been run
                and no textual column can be found.
        """
        return self._filter_by_label("Positive")

    def get_negative_records(self) -> pd.DataFrame:
        """
        Retrieve all records classified as negative.

        Returns:
            A pandas DataFrame containing only negative records.

        Raises:
            SentimentToolError: If sentiment analysis has not been run
                and no textual column can be found.
        """
        return self._filter_by_label("Negative")

    def get_neutral_records(self) -> pd.DataFrame:
        """
        Retrieve all records classified as neutral.

        Returns:
            A pandas DataFrame containing only neutral records.

        Raises:
            SentimentToolError: If sentiment analysis has not been run
                and no textual column can be found.
        """
        return self._filter_by_label("Neutral")

    def get_available_columns(self) -> List[str]:
        """
        List the column names available in the loaded dataset.

        Returns:
            A list of column names.

        Raises:
            SentimentToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()
        return list(self._dataframe.columns)

    def get_dataset_statistics(self) -> Dict[str, object]:
        """
        Compute descriptive statistics for all numeric columns in the
        dataset, including sentiment scores when available.

        Returns:
            A dictionary representation of pandas' describe() output
            for numeric columns, keyed by column name.

        Raises:
            SentimentToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        source = (
            self._sentiment_dataframe
            if self._sentiment_dataframe is not None
            else self._dataframe
        )
        numeric_dataframe = source.select_dtypes(include="number")

        if numeric_dataframe.empty:
            return {}

        return numeric_dataframe.describe().to_dict()

    def export_summary(self) -> Dict[str, object]:
        """
        Produce a complete, structured export of all sentiment facts
        computed by this tool, suitable for consumption by
        CustomerAgent.

        Returns:
            A dictionary combining the sentiment summary, sentiment
            distribution, available columns, and dataset statistics.

        Raises:
            SentimentToolError: If the dataset has not been loaded and
                no textual column can be found.
        """
        sentiment_dataframe = self._ensure_analyzed()

        return {
            "sentiment_summary": self._build_sentiment_summary(sentiment_dataframe),
            "sentiment_distribution": self.get_sentiment_distribution(),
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
            SentimentToolError: If no dataset has been loaded, or the
                loaded dataset is empty.
        """
        if self._dataframe is None:
            raise SentimentToolError(
                "SentimentTool: no dataset has been loaded. Call "
                "load_dataset() first."
            )

        if self._dataframe.empty:
            raise SentimentToolError("SentimentTool: loaded dataset is empty.")

    def _validate_text_column(self, column: Optional[str]) -> None:
        """
        Ensure a text column exists and contains at least one valid
        (non-empty) text value.

        Args:
            column: The column name to validate.

        Raises:
            SentimentToolError: If the column is None, does not exist,
                or contains no valid text.
        """
        if column is None:
            raise SentimentToolError(
                "SentimentTool: no textual column could be identified "
                "in the dataset."
            )

        if column not in self._dataframe.columns:
            raise SentimentToolError(
                f"SentimentTool: required column '{column}' is missing."
            )

        valid_text = (
            self._dataframe[column]
            .dropna()
            .astype(str)
            .str.strip()
        )
        valid_text = valid_text[valid_text != ""]

        if valid_text.empty:
            raise SentimentToolError(
                f"SentimentTool: column '{column}' contains no valid text."
            )

    def _ensure_analyzed(self) -> pd.DataFrame:
        """
        Ensure sentiment analysis has been run, running it with an
        auto-detected column if it has not been.

        Returns:
            The sentiment-annotated DataFrame.

        Raises:
            SentimentToolError: If the dataset has not been loaded, or
                no textual column can be found or validated.
        """
        self._validate_loaded()

        if self._sentiment_dataframe is None:
            return self.analyze_sentiment()

        return self._sentiment_dataframe

    # ------------------------------------------------------------------
    # Private helpers — column detection
    # ------------------------------------------------------------------

    def _find_text_column(self) -> Optional[str]:
        """
        Identify the best-matching textual column in the loaded
        dataset from the known candidate names.

        Matching is case-insensitive and ignores surrounding
        whitespace. Candidates are checked in order of preference, and
        the first match found in the dataset is returned.

        Returns:
            The actual column name from the dataset if a match is
            found, otherwise None.

        Raises:
            SentimentToolError: If the dataset has not been loaded.
        """
        self._validate_loaded()

        normalized_columns = {
            column.strip().lower(): column for column in self._dataframe.columns
        }

        for candidate in TEXT_COLUMN_CANDIDATES:
            match = normalized_columns.get(candidate.strip().lower())
            if match is not None:
                return match

        return None

    # ------------------------------------------------------------------
    # Private helpers — calculations
    # ------------------------------------------------------------------

    def _calculate_sentiment(self, value: object) -> Optional[float]:
        """
        Calculate the sentiment polarity score for a single text
        value.

        Args:
            value: The raw cell value to analyze.

        Returns:
            A polarity score in the range [-1.0, 1.0], or None if the
            value is missing or empty.
        """
        if pd.isna(value):
            return None

        text = str(value).strip()

        if not text:
            return None

        return float(TextBlob(text).sentiment.polarity)

    def _classify_sentiment(self, score: Optional[float]) -> Optional[str]:
        """
        Classify a sentiment polarity score into a categorical label.

        Args:
            score: The polarity score to classify.

        Returns:
            "Positive", "Negative", "Neutral", or None if the score is
            unavailable.
        """
        if score is None:
            return None

        if score > POSITIVE_THRESHOLD:
            return "Positive"

        if score < NEGATIVE_THRESHOLD:
            return "Negative"

        return "Neutral"

    def _build_sentiment_summary(
        self, sentiment_dataframe: pd.DataFrame
    ) -> Dict[str, object]:
        """
        Build a structured sentiment summary from an analyzed
        DataFrame.

        Args:
            sentiment_dataframe: A DataFrame that has already been
                annotated with sentiment scores and labels.

        Returns:
            A dictionary containing the average sentiment score, the
            distribution counts, and the name of the analyzed column.
        """
        scores = sentiment_dataframe[SENTIMENT_SCORE_COLUMN].dropna()
        counts = sentiment_dataframe[SENTIMENT_LABEL_COLUMN].value_counts()

        return {
            "average_sentiment": float(scores.mean()) if not scores.empty else None,
            "positive": int(counts.get("Positive", 0)),
            "negative": int(counts.get("Negative", 0)),
            "neutral": int(counts.get("Neutral", 0)),
            "analyzed_column": self._analyzed_column,
        }

    def _filter_by_label(self, label: str) -> pd.DataFrame:
        """
        Filter the sentiment-annotated DataFrame by a given sentiment
        label.

        Args:
            label: The sentiment label to filter by ("Positive",
                "Negative", or "Neutral").

        Returns:
            A pandas DataFrame containing only records matching the
            given label.

        Raises:
            SentimentToolError: If sentiment analysis has not been run
                and no textual column can be found.
        """
        sentiment_dataframe = self._ensure_analyzed()
        return sentiment_dataframe[
            sentiment_dataframe[SENTIMENT_LABEL_COLUMN] == label
        ].copy()