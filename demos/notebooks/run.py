"""Runs notebooks and keeps what their cells show, without Jupyter.

    python demos/notebooks/run.py [notebook.ipynb ...]      all of them if none is named
    python demos/notebooks/run.py --check                   run them, change nothing, say whether a cell fails

In Jupyter, VS Code or Mode they are ordinary notebooks. This is for filling in their outputs, and for testing them.
"""
import ast
import base64
import contextlib
import glob
import io
import json
import linecache
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def shown(value):
    data = {"text/plain": repr(value).splitlines(True)}
    if hasattr(value, "_repr_png_"):
        data["image/png"] = base64.b64encode(value._repr_png_()).decode()
    return data


def run(path, keep):
    with open(path, encoding="utf-8") as f:
        book = json.load(f)
    space, count, fine = {"__name__": "__main__"}, 0, True
    space["display"] = lambda *values: outputs.extend({"output_type": "display_data", "data": shown(v), "metadata": {}} for v in values)
    for cell in book["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        source, name, outputs = "".join(cell["source"]), f"<cell {count}>", []
        linecache.cache[name] = len(source), None, source.splitlines(True), name       # so that inspect finds the source of functions
        said = io.StringIO()
        try:
            tree = ast.parse(source, name)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) and not source.rstrip().endswith(";") else None
            with contextlib.redirect_stdout(said):
                exec(compile(tree, name, "exec"), space)
                value = eval(compile(ast.Expression(last.value), name, "eval"), space) if last else None
        except Exception as e:
            fine, value = False, None
            outputs.append({"output_type": "error", "ename": type(e).__name__, "evalue": str(e), "traceback": traceback.format_exc().splitlines()})
            print(f"{os.path.basename(path)}, cell {count}: {type(e).__name__}: {e}", file=sys.stderr)
        if said.getvalue():
            outputs.insert(0, {"output_type": "stream", "name": "stdout", "text": said.getvalue().splitlines(True)})
        if value is not None:
            outputs.append({"output_type": "execute_result", "execution_count": count, "data": shown(value), "metadata": {}})
        cell["outputs"], cell["execution_count"] = outputs, count
        if not fine:
            break
    if keep and fine:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(book, f, indent=1, ensure_ascii=False)
            f.write("\n")
    print(f"{os.path.basename(path)}: {count} cells, {'fine' if fine else 'FAILED'}")
    return fine


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    names = [a for a in sys.argv[1:] if a != "--check"] or sorted(glob.glob(os.path.join(HERE, "*.ipynb")))
    sys.exit(not all([run(name, "--check" not in sys.argv) for name in names]))
