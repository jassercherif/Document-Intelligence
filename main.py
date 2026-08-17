"""Entry point -- run with: python main.py  (or: uvicorn app.app:app)"""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.app:app",
        host="0.0.0.0",
        port=8000,
        reload=os.getenv("RELOAD", "true").lower() == "true",
    )
