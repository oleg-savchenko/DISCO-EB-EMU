#!/usr/bin/env python3
"""
Execute a .ipynb without Jupyter (none is installed in our envs): run the code cells in order
in one namespace, from the notebook's directory, and write text output, errors and matplotlib
figures back into the notebook as standard nbformat-4 outputs. IPython magics (%...) are
skipped. Stops at the first failing cell and saves what ran.

    ~/bin/crun -e discoeb python run_notebook.py NOTEBOOK.ipynb [--out EXECUTED.ipynb]
"""
import argparse
import base64
import contextlib
import io
import json
import os
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class Tee(io.StringIO):
    """Collects text and also echoes it to the job log."""
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def write(self, s):
        self.stream.write(s)
        self.stream.flush()
        return super().write(s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("notebook")
    p.add_argument("--out", default=None, help="default: overwrite the input notebook")
    a = p.parse_args()
    path = os.path.abspath(a.notebook)
    out = os.path.abspath(a.out or a.notebook)
    nb = json.load(open(path))
    os.chdir(os.path.dirname(path))
    ns = {"__name__": "__main__"}
    count = 0
    import sys
    for ci, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        count += 1
        src = "".join(cell["source"])
        code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
        outputs = []
        buf = Tee(sys.__stdout__)
        t0 = time.time()
        print(f"\n### cell {ci} (execution {count})", file=sys.__stdout__, flush=True)
        err = None
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(code, f"<cell {ci}>", "exec"), ns)
        except Exception as e:                                   # noqa: BLE001
            err = e
            tb = traceback.format_exc()
        text = buf.getvalue()
        if text:
            outputs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
        for num in plt.get_fignums():
            fig = plt.figure(num)
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=100, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(png.getvalue()).decode(),
                                     "text/plain": [f"<Figure {num}>"]}})
            plt.close(fig)
        if err is not None:
            outputs.append({"output_type": "error", "ename": type(err).__name__, "evalue": str(err),
                            "traceback": tb.splitlines()})
            print(tb, file=sys.__stdout__, flush=True)
        cell["outputs"] = outputs
        cell["execution_count"] = count
        print(f"### cell {ci} done in {time.time() - t0:.1f} s", file=sys.__stdout__, flush=True)
        json.dump(nb, open(out, "w"), indent=1)                   # save after every cell
        if err is not None:
            raise SystemExit(f"stopped at cell {ci}: {type(err).__name__}: {err}")
    print(f"\nexecuted {count} code cells -> {out}", file=sys.__stdout__)


if __name__ == "__main__":
    main()
