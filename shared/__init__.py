# SciAI Shared Module - Common code for both frontends
# Re-exports from existing modules to avoid code duplication

from pathlib import Path
import os
import sys
import subprocess

# Configuration
from _infra.config import load_settings, get_settings, Settings

# Database and Weaviate connections
from store import db, weav

# App paths
APP_ROOT = Path(__file__).resolve().parent.parent
PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)

# Load settings
settings = load_settings()

__all__ = [
    "load_settings",
    "get_settings",
    "Settings",
    "db",
    "weav",
    "APP_ROOT",
    "PYTHON_BIN",
    "settings",
]
