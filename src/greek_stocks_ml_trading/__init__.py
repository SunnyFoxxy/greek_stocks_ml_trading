"""Greek stocks ML trading: end-to-end pipeline for Euronext Athens stocks."""


def main() -> None:
    """Entry point for `uv run greek-stocks-ml-trading`."""
    from greek_stocks_ml_trading.pipeline import main as pipeline_main
    pipeline_main()
