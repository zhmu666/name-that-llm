"""Embed the tested baseline in a self-contained Kaggle Notebook."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "src/baseline.py").read_text(encoding="utf-8")
source = source.split("\ndef main():", 1)[0].rstrip()
cells = [source, 'run(kaggle_data(), Path("/kaggle/working"))']
notebook = {
    "cells": [
        {
            "id": cell_id,
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": code.splitlines(keepends=True),
        }
        for cell_id, code in zip(("baseline-core", "run-baseline"), cells, strict=True)
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
(ROOT / "kaggle/baseline.ipynb").write_text(
    json.dumps(notebook, indent=2) + "\n", encoding="utf-8"
)
