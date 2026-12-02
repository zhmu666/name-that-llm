"""Build the independent, offline EXP-002 submission after the CV gate passes."""

import argparse
import json
from pathlib import Path

from nbformat.v4 import new_code_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]


def build(selection, output):
    config = json.loads(selection.read_text(encoding="utf-8"))["selected"]
    if config is None:
        raise ValueError("No EXP-002 configuration passed the submission gate.")
    sources = {
        name: (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        for name in ("baseline", "stylometric_features", "exp002")
    }
    # Register independent modules to preserve the exact locally tested namespaces.
    setup = (
        "import sys\nfrom types import ModuleType\n\n"
        "def load_source(name, source):\n"
        "    module = ModuleType(name)\n"
        "    sys.modules[name] = module\n"
        "    exec(compile(source, name + '.py', 'exec'), module.__dict__)\n\n"
    )
    for name, source in sources.items():
        setup += f"load_source({name!r}, {source!r})\n"

    run = (
        "from pathlib import Path\n"
        "from baseline import kaggle_data\n"
        "from exp002 import Config, submit_predictions\n\n"
        f"config = Config(**{config!r})\n"
        'submit_predictions(kaggle_data(), Path("/kaggle/working"), config)\n'
    )
    notebook = new_notebook(cells=[new_code_cell(setup), new_code_cell(run)])
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(notebook, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.selection, args.output)
