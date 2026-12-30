"""Allow `python -m promptgate ...` invocation."""

from promptgate.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
