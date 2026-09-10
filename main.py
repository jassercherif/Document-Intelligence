"""Entry point -- run with: python main.py  (or: uvicorn app.app:app)"""
import os
import sys

# Must be set before ANY third-party import (litellm) -- uvicorn's
# reloader spawns a child process that re-imports everything; placing
# the env var here guarantees it exists in the process environment
# before litellm's __init__.py reads it.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOG", "ERROR")

# litellm prints provider-list info directly to stdout during import,
# bypassing Python's logging.  Temporarily redirect stdout to /dev/null
# so those messages are swallowed.
_real_stdout = sys.stdout
sys.stdout = open(os.devnull, "w")
try:
    import litellm  # noqa: F401  – warm up litellm silently
    litellm.suppress_debug_info = True
finally:
    sys.stdout.close()
    sys.stdout = _real_stdout

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(
        "app.app:app",
        host="0.0.0.0",
        port=8000,
        reload=os.getenv("RELOAD", "true").lower() == "true",
    )
