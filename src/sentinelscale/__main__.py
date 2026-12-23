"""Allow executing SentinelScale via `python3 -m sentinelscale`."""

from sentinelscale.controller.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
