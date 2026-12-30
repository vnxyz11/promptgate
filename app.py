"""Root ASGI entrypoint for Vercel, uvicorn, and container deployments."""

import os

import uvicorn

from promptgate.web import app

__all__ = ["app"]


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
