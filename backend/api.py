"""Compatibility import: both backend entrypoints serve the same API."""
from backend.app.main import app

__all__ = ["app"]
