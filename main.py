"""Entry point -- run with: python main.py  (or: uvicorn app.app:app)"""
import os

# Must be set before ANY third-party import (litellm) -- uvicorn's
# reloader spawns a child process that re-imports everything; placing
# the env var here guarantees it exists in the process environment
# before litellm's __init__.py reads it.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOG", "WARNING")

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(
        "app.app:app",
        host="0.0.0.0",
        port=8000,
        reload=os.getenv("RELOAD", "true").lower() == "true",
    )
