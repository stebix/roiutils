__version__ = "0.1.0"


def main() -> None:
    """Entry point for the ``roiutils`` CLI (lazy import)."""
    from roiutils.cli import cli

    cli()
