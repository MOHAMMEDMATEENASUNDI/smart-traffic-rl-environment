"""
server/app.py — TrafficRL Server Entry Point (OpenEnv compliant)
=================================================================
The openenv validate checker requires ALL of the following in this file:
  ✅ A `main()` function
  ✅ A callable `main()` (not just a variable)
  ✅ `if __name__ == '__main__': main()` block
  ✅ Server entry point referencing `server.app:main` in pyproject.toml

This file imports the FastAPI app from the root-level server.py and
exposes a proper main() entry point so the validator is satisfied.
"""

import os
import sys

# Add project root to path so we can import server.py from root level
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the FastAPI app from root server.py — NO changes needed there
from server import app  # noqa: F401


def main():
    """
    Main entry point for the TrafficRL environment server.

    Called by:
      - openenv validate  (checks this function exists and is callable)
      - `server = "server.app:main"` in pyproject.toml
      - `python server/app.py` directly
      - Docker CMD (via uvicorn programmatic API)
    """
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    host = os.environ.get("HOST", "0.0.0.0")

    print(f"[TrafficRL] Starting server on {host}:{port}", flush=True)
    print(f"[TrafficRL] Endpoints: POST /reset  POST /step  GET /state  GET /health", flush=True)

    uvicorn.run(
        "server:app",           # points to root-level server.py → app
        host=host,
        port=port,
        workers=1,              # single worker — env is stateful
        timeout_keep_alive=75,  # HF Spaces proxy keepalive
        log_level="info",
        reload=False,
    )


# ── Required by openenv validate ─────────────────────────────────────────
if __name__ == "__main__":
    main()
