"""Compatibility shim re-exporting FastAPI app from root main.py."""

from main import app

__all__ = ["app"]
