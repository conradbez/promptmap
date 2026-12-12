"""Run the promptmap server: python -m promptmap.server"""

from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description="promptmap HTTP server")
    p.add_argument("--map-dir", default="map")
    p.add_argument("--validation-dir", default="validation")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    try:
        import uvicorn
    except ImportError:
        raise SystemExit("uvicorn is required. Install with: pip install uvicorn")
    from promptmap.server.app import create_app
    uvicorn.run(create_app(map_dir=args.map_dir, validation_dir=args.validation_dir), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
