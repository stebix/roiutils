"""Tests for roiutils._logging: setup_logging and get_logger."""

from __future__ import annotations

import logging
from pathlib import Path

import structlog

from roiutils._logging import setup_logging, get_logger


class TestSetupLogging:
    """Tests for the setup_logging function."""

    def test_setup_logging_creates_log_dir(self, tmp_path: Path) -> None:
        log_dir = tmp_path / "logs"
        assert not log_dir.exists()
        setup_logging(log_dir=log_dir)
        assert log_dir.is_dir()

    def test_setup_logging_configures_handlers(self, tmp_path: Path) -> None:
        log_dir = tmp_path / "logs"
        setup_logging(log_dir=log_dir)
        root = logging.getLogger()
        assert len(root.handlers) == 2

    def test_setup_logging_verbose_level(self, tmp_path: Path) -> None:
        log_dir = tmp_path / "logs"
        setup_logging(log_dir=log_dir, console_level=logging.DEBUG)
        root = logging.getLogger()
        console_handler = root.handlers[0]
        assert console_handler.level == logging.DEBUG


class TestGetLogger:
    """Tests for the get_logger function."""

    def test_get_logger_returns_bound_logger(self) -> None:
        logger = get_logger("test_module")
        # structlog.get_logger returns a BoundLoggerLazyProxy that resolves
        # to BoundLogger on first use; verify it has the expected interface.
        assert hasattr(logger, "bind")
        assert hasattr(logger, "info")
        assert hasattr(logger, "debug")
        assert "BoundLoggerLazyProxy" in type(logger).__name__
