"""Build all report LaTeX tables and figures from recorded experiment outputs."""
from . import graduate_assets, report_assets, transition_bank_assets


def main() -> None:
    report_assets.build()
    graduate_assets.build()
    transition_bank_assets.build()


if __name__ == "__main__":
    main()
