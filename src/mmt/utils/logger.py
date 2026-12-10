"""
Logging utilities for the GenToka.

This module provides a small helper to set up a logger that writes to both:

  - stdout (so you see logs in the console),
  - an optional log file under a given output directory (e.g., runs/.../out.log).

Typical usage in a script:

    from pathlib import Path
    from mmt.utils.logger import setup_logging

    logger = setup_logging(Path("runs/example"))
    logger.info("Starting training")

"""

from __future__ import annotations

import sys
from pathlib import Path
import logging as py_logging


# ======================================================================================================================
class _BlankLineFormatter(py_logging.Formatter):
    """Formatter that emits true blank lines when message is empty."""

    # ------------------------------------------------------------------------------------------------------------------
    def format(self, record: py_logging.LogRecord) -> str:
        """Format the specified `record`."""
        if record.getMessage() == "":
            return ""
        return super().format(record=record)


# ----------------------------------------------------------------------------------------------------------------------
def setup_logging(
    run_dir: Path,
    *,
    logger_name: str = "mmt",
    level: str = "INFO",
    log_to_file: bool = True,
    filename: str | None = "out.log",
    console: bool = True,
) -> py_logging.Logger:
    """
    Create (or retrieve) a logger configured for console + optional file logging.

    Parameters
    ----------
    run_dir : Path
        Directory where the log file should be created. The directory will be created if it does not exist.
    logger_name : str
        Name of the logger to create/retrieve. Using different names lets you separate logs from different entrypoints,
        if needed.
        Optional. Default: "mmt"
    level : str
        Logging level as a string, e.g., "INFO", "DEBUG", "WARNING".
        Optional. Default: "INFO".
    log_to_file : bool
        If True, add a FileHandler pointing to `output_dir / filename`.
        Optional. Default: True.
    filename : str | None
        Name of the log file. If None, file logging is disabled.
        Optional. Default: "out.log".
    console : bool
        True to print logs.
        Optional. Default: True.

    Returns
    -------
    logger : py_logging.Logger
        Configured logger instance.

    Configure the named logger once per process. A single formatter is
    shared between console and optional run_dir/filename file output, with
    the configured severity threshold. Returning an already-configured
    logger avoids duplicate handlers on repeated entrypoint setup; propagation
    to the root logger is disabled.
    """

    logger = py_logging.getLogger(logger_name)

    # If the logger already has handlers, assume we've configured it before.
    if logger.handlers:
        return logger

    level_value = getattr(py_logging, level.upper(), py_logging.INFO)
    logger.setLevel(level_value)

    # Common formatter for all handlers.
    # Use the same timestamp and logger name in console output and the persistent run log.
    formatter = _BlankLineFormatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    if console:
        console_handler = py_logging.StreamHandler(stream=sys.stdout)
        console_handler.setFormatter(fmt=formatter)
        logger.addHandler(hdlr=console_handler)

    # Optional file handler.
    if log_to_file and (filename is not None):
        output_dir = Path(run_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename

        file_handler = py_logging.FileHandler(filename=file_path, mode="a")
        file_handler.setFormatter(fmt=formatter)
        logger.addHandler(hdlr=file_handler)

    # Do not propagate to the root logger to avoid duplicate logs.
    logger.propagate = False

    return logger
