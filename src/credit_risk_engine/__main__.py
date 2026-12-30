"""Allow invoking the package via `python -m credit_risk_engine`."""

from credit_risk_engine.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
