"""Multi-page Streamlit entry point for Ligand Identification Visualizations.

Run from the repository root:
    uv run streamlit run src/visualizations/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(
    layout="wide",
    page_title="Ligand & Point Cloud Visualizer",
    page_icon="🧪",
)

VIZ_DIR = Path(__file__).resolve().parent

pages = [
    st.Page(
        str(VIZ_DIR / "ligand_cloud_viewer.py"),
        title="Ligand & 5-Cloud Viewer",
        icon="🧬",
        default=True,
    ),
    st.Page(
        str(VIZ_DIR / "class_explorer.py"),
        title="Class Explorer",
        icon="🔬",
    ),
    st.Page(
        str(VIZ_DIR / "xai_explorer.py"),
        title="XAI Explorer",
        icon="🧠",
    ),
    st.Page(
        str(VIZ_DIR / "blob_visualization.py"),
        title="Transform Stack Playground",
        icon="⚙️",
    ),
]

pg = st.navigation(pages)
pg.run()
