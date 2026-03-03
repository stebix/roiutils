"""Tests for roiutils.cli using click.testing.CliRunner."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from click.testing import CliRunner

from roiutils.cli import cli


class TestCLI:
    """Tests for the Click CLI entry point."""

    def test_cli_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "ZARR_PATH" in result.output

    def test_cli_missing_arg(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, [])
        assert result.exit_code != 0

    def test_cli_nonexistent_zarr(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["/nonexistent/path/fake.zarr"])
        assert result.exit_code != 0

    def test_cli_verbose_sets_debug(
        self, tmp_path: Path, monkeypatch: "pytest.MonkeyPatch"
    ) -> None:
        import logging

        zarr_dir = tmp_path / "test.zarr"
        zarr_dir.mkdir()

        captured_level = {}
        original_setup = None

        def mock_setup_logging(
            log_dir=None, console_level=logging.INFO, file_level=logging.DEBUG
        ):
            captured_level["console_level"] = console_level

        mock_run = MagicMock()
        mock_load_config = MagicMock(return_value=MagicMock())

        monkeypatch.setattr("roiutils.cli.setup_logging", mock_setup_logging)
        monkeypatch.setattr("roiutils.config.load_config", mock_load_config)
        monkeypatch.setattr("roiutils.app.run", mock_run)

        runner = CliRunner()
        result = runner.invoke(cli, [str(zarr_dir), "--verbose"])
        assert result.exit_code == 0, result.output
        assert captured_level["console_level"] == logging.DEBUG

    def test_cli_calls_run(
        self, tmp_path: Path, monkeypatch: "pytest.MonkeyPatch"
    ) -> None:
        zarr_dir = tmp_path / "test.zarr"
        zarr_dir.mkdir()

        mock_setup = MagicMock()
        mock_run = MagicMock()
        mock_config = MagicMock()
        mock_load_config = MagicMock(return_value=mock_config)

        monkeypatch.setattr("roiutils.cli.setup_logging", mock_setup)
        monkeypatch.setattr("roiutils.config.load_config", mock_load_config)
        monkeypatch.setattr("roiutils.app.run", mock_run)

        runner = CliRunner()
        result = runner.invoke(cli, [str(zarr_dir)])
        assert result.exit_code == 0, result.output
        mock_run.assert_called_once()
        call_args = mock_run.call_args
        assert call_args[0][0] == zarr_dir
        assert call_args[0][1] is mock_config


import pytest
