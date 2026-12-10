"""CLI entry point: `revo3-studio` or `python -m revo3_studio`."""
from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .server import create_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Revo3 Studio: universal monitoring, replay, fault-slice, and tactile calibration workbench for Revo3 U21T."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN access on robot station)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP/WebSocket port")
    parser.add_argument(
        "--data-dir",
        action="append",
        type=Path,
        default=None,
        help="Additional directory containing Revo3 JSONL logs (repeatable)",
    )
    parser.add_argument("--slices-dir", type=Path, default=None, help="Output root for exported AI Fault Slices")
    parser.add_argument("--recordings-dir", type=Path, default=None, help="Output directory for live recordings")
    args = parser.parse_args(argv)

    app = create_app(
        data_dirs=args.data_dir,
        slices_dir=args.slices_dir,
        recordings_dir=args.recordings_dir,
    )
    print(f"Revo3 Studio listening on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
