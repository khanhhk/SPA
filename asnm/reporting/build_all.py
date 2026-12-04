"""Build all report LaTeX tables and figures from recorded experiment outputs."""
from . import graduate_assets, motivation_assets, posterior_assets, report_assets, transition_bank_assets


def main() -> None:
    report_assets.build()
    graduate_assets.build()
    transition_bank_assets.build()
    posterior_assets.build()
    motivation_assets.build()


if __name__ == "__main__":
    main()
