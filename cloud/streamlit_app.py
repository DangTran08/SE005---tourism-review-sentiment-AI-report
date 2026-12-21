"""Entry point for Streamlit Community Cloud.

Streamlit Cloud reads the requirements.txt next to this file, which adds the
packages needed to convert the Vietnamese model on first start (there is no
Docker build step there). Everything else is the normal app.py.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
