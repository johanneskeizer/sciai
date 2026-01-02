#!/usr/bin/env python3
"""
SciAI Research Frontend
-----------------------
Research-focused interface: Research, Bibliometrics, Cluster Map, MeSH Analysis

Run with: streamlit run app_research.py --server.port 8501
"""
import os
from pathlib import Path

# Set frontend mode BEFORE the core app loads
os.environ["SCIAI_FRONTEND"] = "research"

# Execute the core app (streamlit apps execute on import)
app_core_path = Path(__file__).parent / "app_core.py"
exec(compile(open(app_core_path).read(), app_core_path, 'exec'))
