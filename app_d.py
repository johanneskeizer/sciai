#!/usr/bin/env python3
"""
SciAI Data Management Frontend
------------------------------
Data acquisition and transformation: Harvest, Ingest, Metadata, Fulltext, Websites, Uploads

Run with: streamlit run app_datamgmt.py --server.port 8502
"""
import os
from pathlib import Path

# Set frontend mode BEFORE the core app loads
os.environ["SCIAI_FRONTEND"] = "datamgmt"

# Execute the core app (streamlit apps execute on import)
app_core_path = Path(__file__).parent / "app_core.py"
exec(compile(open(app_core_path).read(), app_core_path, 'exec'))
