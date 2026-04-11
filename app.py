"""
server/app.py — TrafficRL Server Entry Point
=============================================
The openenv validate checker requires a file at `server/app.py`.
This file imports and re-exports the FastAPI app from server.py
so both paths work: `server:app` AND `server.app:app`.

No changes to your actual logic — this is purely a compatibility shim.
"""

import sys
import os

# Add project root to path so we can import server.py from root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the FastAPI app from the root-level server.py
from server import app  # noqa: F401

# This file satisfies the openenv validate check:
# "Missing server/app.py"
