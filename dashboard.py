"""Streamlit entry point: `uv run streamlit run dashboard.py`.

Streamlit re-executes this script on every interaction, so the dashboard module is
run afresh each time rather than imported once.
"""

import runpy

runpy.run_module("local_review_intelligence.dashboard", run_name="__main__")
