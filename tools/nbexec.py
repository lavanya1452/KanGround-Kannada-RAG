# -*- coding: utf-8 -*-
"""Minimal notebook builder + executor (no Jupyter dependency).

Executes code cells top-to-bottom in one namespace, captures stdout/stderr and every
matplotlib figure, and writes a valid nbformat-4 .ipynb with the real outputs and
execution counts.  If an exception occurs, the traceback is stored in the cell and
execution stops (so a broken notebook can never be shipped silently).
"""
import base64, contextlib, io, json, os, sys, traceback, time


def _src(s):
    lines = s.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def build(cells, out_path, workdir, kernel_name="python3"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.chdir(workdir)
    ns = {"__name__": "__main__"}
    nb_cells, n = [], 0
    t0 = time.time()
    for kind, text in cells:
        if kind == "md":
            nb_cells.append(dict(cell_type="markdown", metadata={}, source=_src(text)))
            continue
        n += 1
        buf_out, buf_err = io.StringIO(), io.StringIO()
        outputs, failed = [], False
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            try:
                exec(compile(text, f"<cell {n}>", "exec"), ns)
            except Exception:
                failed = True
                tb = traceback.format_exc()
        if buf_out.getvalue():
            outputs.append(dict(output_type="stream", name="stdout", text=_src(buf_out.getvalue())))
        if buf_err.getvalue().strip():
            outputs.append(dict(output_type="stream", name="stderr", text=_src(buf_err.getvalue())))
        for num in plt.get_fignums():
            fig = plt.figure(num)
            b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
            outputs.append(dict(output_type="display_data", metadata={},
                                data={"image/png": base64.b64encode(b.getvalue()).decode(),
                                      "text/plain": [f"<Figure {num}>"]}))
        plt.close("all")
        if failed:
            outputs.append(dict(output_type="error", ename="Error", evalue="see traceback",
                                traceback=tb.split("\n")))
        nb_cells.append(dict(cell_type="code", execution_count=n, metadata={}, outputs=outputs,
                             source=_src(text)))
        sys.__stdout__.write(f"[cell {n}] {'FAILED' if failed else 'ok'} ({time.time()-t0:.1f}s)\n")
        if failed:
            sys.__stdout__.write(tb)
            break
    nb = dict(nbformat=4, nbformat_minor=4, cells=nb_cells,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name=kernel_name),
                            language_info=dict(name="python", version=sys.version.split()[0])))
    json.dump(nb, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return not failed
