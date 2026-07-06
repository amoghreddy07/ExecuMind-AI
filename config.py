"""
config.py

Config: centralized configuration module for ExecuMind AI.

Every module in the project should obtain configuration values from
this file instead of hardcoding them. This module contains no
business logic, performs no AI reasoning, never communicates with
Gemini, and never reads datasets. It simply exposes configuration
values.
"""

import logging
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class ConfigError(Exception):
    """Raised when critical configuration is missing or invalid."""


def _str_to_bool(value: str) -> bool:
    """
    Convert a string environment variable value into a boolean.

    Args:
        value: The raw string value to convert.

    Returns:
        True if the value represents a truthy string ("1", "true",
        "yes", "on", case-insensitive), False otherwise.
    """
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """
    Centralized, static configuration for the ExecuMind AI project.

    Config exposes project-wide constants (project metadata, Gemini
    settings, Streamlit settings, directory paths) as class-level
    attributes. Values that may vary between environments are read
    from environment variables via os.getenv(), with sensible
    defaults provided when a variable is not defined.

    All project paths are built relative to this file using
    pathlib.Path, so the project can be relocated without requiring
    any hardcoded absolute paths.

    This class holds no business logic. It performs no AI reasoning,
    makes no Gemini calls, and never reads datasets.
    """

    # ------------------------------------------------------------------
    # Project
    # ------------------------------------------------------------------

    PROJECT_NAME: str = "ExecuMind AI"
    PROJECT_VERSION: str = "1.0.0"
    DEBUG: bool = _str_to_bool(os.getenv("DEBUG", "false"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()

    # ------------------------------------------------------------------
    # Gemini
    # ------------------------------------------------------------------

    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
    GEMINI_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.7"))
    GEMINI_MAX_OUTPUT_TOKENS: int = int(
        os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "2048")
    )

    # ------------------------------------------------------------------
    # Streamlit
    # ------------------------------------------------------------------

    PAGE_TITLE: str = os.getenv("PAGE_TITLE", "ExecuMind AI")
    PAGE_ICON: str = os.getenv("PAGE_ICON", "🧠")
    LAYOUT: str = os.getenv("LAYOUT", "wide")

    # ------------------------------------------------------------------
    # Directories
    # ------------------------------------------------------------------

    BASE_DIR: Path = Path(__file__).resolve().parent
    DATA_DIR: Path = BASE_DIR / "data"
    TOOLS_DIR: Path = BASE_DIR / "tools"
    CORE_DIR: Path = BASE_DIR / "core"
    UI_DIR: Path = BASE_DIR / "ui"
    AGENTS_DIR: Path = BASE_DIR / "agents"

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    DEFAULT_DATASET_DIRECTORY: Path = DATA_DIR
    LOG_DIRECTORY: Path = BASE_DIR / "logs"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def validate(cls) -> None:
        """
        Validate critical configuration values.

        Ensures that required project directories exist and that
        essential settings (such as the Gemini model name) are not
        empty. This does not validate optional settings like
        GEMINI_API_KEY, since it may legitimately be unset outside of
        Gemini-calling contexts.

        Raises:
            ConfigError: If a required directory is missing or a
                critical setting is invalid.
        """
        cls._validate_directory(cls.BASE_DIR)
        cls._validate_directory(cls.TOOLS_DIR)
        cls._validate_directory(cls.CORE_DIR)

        if not cls.GEMINI_MODEL or not cls.GEMINI_MODEL.strip():
            raise ConfigError("Config: GEMINI_MODEL must not be empty.")

        if not cls.PROJECT_NAME or not cls.PROJECT_NAME.strip():
            raise ConfigError("Config: PROJECT_NAME must not be empty.")

        logger.info("Config: validation passed.")

    @classmethod
    def ensure_runtime_directories(cls) -> None:
        """
        Create runtime directories that are safe to auto-create (data
        and log directories) if they do not already exist.

        This does not create BASE_DIR, TOOLS_DIR, CORE_DIR, UI_DIR, or
        AGENTS_DIR, since those are expected to already exist as part
        of the source tree.
        """
        for directory in (cls.DATA_DIR, cls.LOG_DIRECTORY):
            directory.mkdir(parents=True, exist_ok=True)

        logger.info("Config: runtime directories ensured.")

    @classmethod
    def as_dict(cls) -> dict:
        """
        Export the current configuration as a plain dictionary,
        suitable for logging or debugging.

        Returns:
            A dictionary mapping configuration attribute names to
            their current values. Paths are converted to strings.
        """
        return {
            "PROJECT_NAME": cls.PROJECT_NAME,
            "PROJECT_VERSION": cls.PROJECT_VERSION,
            "DEBUG": cls.DEBUG,
            "LOG_LEVEL": cls.LOG_LEVEL,
            "GEMINI_MODEL": cls.GEMINI_MODEL,
            "GEMINI_TEMPERATURE": cls.GEMINI_TEMPERATURE,
            "GEMINI_MAX_OUTPUT_TOKENS": cls.GEMINI_MAX_OUTPUT_TOKENS,
            "PAGE_TITLE": cls.PAGE_TITLE,
            "PAGE_ICON": cls.PAGE_ICON,
            "LAYOUT": cls.LAYOUT,
            "BASE_DIR": str(cls.BASE_DIR),
            "DATA_DIR": str(cls.DATA_DIR),
            "TOOLS_DIR": str(cls.TOOLS_DIR),
            "CORE_DIR": str(cls.CORE_DIR),
            "UI_DIR": str(cls.UI_DIR),
            "AGENTS_DIR": str(cls.AGENTS_DIR),
            "DEFAULT_DATASET_DIRECTORY": str(cls.DEFAULT_DATASET_DIRECTORY),
            "LOG_DIRECTORY": str(cls.LOG_DIRECTORY),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_directory(directory: Path) -> None:
        """
        Ensure a required project directory exists.

        Args:
            directory: The directory path to validate.

        Raises:
            ConfigError: If the directory does not exist or is not a
                directory.
        """
        if not directory.exists() or not directory.is_dir():
            raise ConfigError(
                f"Config: required directory '{directory}' does not exist."
            )