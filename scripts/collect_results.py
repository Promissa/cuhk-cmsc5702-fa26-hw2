#!/usr/bin/env python3
"""Collect benchmark outputs into the Excel template.

    python3 scripts/collect_results.py <results_dir> <template.xlsx> <out.xlsx> [--csv out.csv]

Select a log directory. Use --also DIR for separate sweeps. Expected files:
  CCL_MPI_<nodes>n_<tpn>t_<X>_<jobid>.out   (from sbatch_ccl_mpi.sh)
  seq_<X>_r<k>.out, cuda_<X>_r<k>.out       (from cluster_sweep.sh)

For each configuration the first five successful runs (MPI: in job-id order)
fill runtime1..runtime5. Missing / failed runs stay blank (never 0).
p = 1 MPI rows (nodes = 1, cores/node = 1) are inserted at the top of each
image block, and the p and Command formulas are rewritten for every row.
Iteration counts are also written to the CSV (useful for the model).
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]

TIME_RE = re.compile(r"Elapsed time:\s*(\d+(?:\.\d+)?) seconds")
ITER_RE = re.compile(r"Converged successfully in (\d+) iterations")
GRID_RE = re.compile(r"Process grid:\s*(\d+)x(\d+)")
MPI_RE = re.compile(r"CCL_MPI_(\d+)n_(\d+)t_([A-D])_(\d+)\.out$")
SC_RE = re.compile(r"(seq|cuda)_([A-D])_r(\d+)\.out$")
IMAGES = "ABCD"


def parse(path, ranks=None):
    text = path.read_text(errors="replace")
    t, it, g = TIME_RE.search(text), ITER_RE.search(text), GRID_RE.search(text)
    if not t or not it or float(t.group(1)) <= 0 or "CCL verification PASS" not in text.splitlines():
        return None
    if ranks is not None and (not g or int(g[1]) * int(g[2]) != ranks):
        return None
    return {"time": float(t.group(1)), "iters": int(it.group(1)),
            "grid": f"{g.group(1)}x{g.group(2)}" if g else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", type=Path, default=ROOT / "log")
    ap.add_argument("template", nargs="?", default=ROOT / "report/cmsc5702-2026-assignment2-times.xlsx")
    ap.add_argument("out", nargs="?", default=ROOT / "report/collected.xlsx")
    ap.add_argument("--also", action="append", type=Path, default=[])
    ap.add_argument("--csv")
    a = ap.parse_args()

    logs = []
    for folder in [a.results, *a.also]:
        if not folder.is_dir():
            ap.error(f"missing directory: {folder}")
        logs.extend(folder.glob("*.out"))
    if not logs:
        ap.error("no .out files here. Select a log/sweep-* directory or wait for jobs")
    if Path(a.out).resolve() == Path(a.template).resolve():
        ap.error("use a separate output workbook")
    mpi = defaultdict(list)       # (img, nodes, tpn) -> [(jobid, rec)]
    other = defaultdict(list)     # (kind, img) -> [(run, rec)]
    for f in sorted(logs):
        m = MPI_RE.fullmatch(f.name)
        if m:
            rec = parse(f, int(m[1]) * int(m[2]))
            if rec:
                mpi[(m.group(3), int(m.group(1)), int(m.group(2)))].append((int(m.group(4)), rec))
            continue
        m = SC_RE.fullmatch(f.name)
        if m:
            rec = parse(f)
            if rec:
                other[(m.group(1), m.group(2))].append((int(m.group(3)), rec))

    if not mpi and not other:
        ap.error("no verified runs found")
    wb = openpyxl.load_workbook(a.template)
    rows_out = []

    def fill(ws, row, recs):
        recs = [r for _, r in sorted(dict(recs).items())][:5]
        for i in range(5):
            ws.cell(row=row, column=ws_col[ws.title] + i).value = recs[i]["time"] if i < len(recs) else None
        return recs

    ws_col = {"Sequential": 2, "CUDA": 2, "MPI": 5}

    for sheet, kind in (("Sequential", "seq"), ("CUDA", "cuda")):
        ws = wb[sheet]
        for row in range(2, ws.max_row + 1):
            label = ws.cell(row=row, column=1).value
            if isinstance(label, str) and label[:1] in IMAGES and "(" in label:
                img = label[0]
                ws.cell(row=row, column=7).value = f"./scripts/cluster_sweep.sh --submit {kind} 5"
                recs = fill(ws, row, other[(kind, img)])
                for r in recs:
                    rows_out.append([sheet, img, 1, 1, 1, r["time"], r["iters"], r["grid"]])

    ws = wb["MPI"]
    # Insert p = 1 rows at the start of each image block (bottom-up keeps indices valid).
    starts = []
    prev = None
    for row in range(2, ws.max_row + 1):
        label = ws.cell(row=row, column=1).value
        if isinstance(label, str) and label[:1] in IMAGES and "(" in label:
            if label != prev:
                starts.append((row, label))
            prev = label
    have_p1 = any(ws.cell(row=r, column=2).value == 1 and ws.cell(row=r, column=3).value == 1
                  for r in range(2, ws.max_row + 1))
    if not have_p1:
        for row, label in reversed(starts):
            ws.insert_rows(row)
            ws.cell(row=row, column=1).value = label
            ws.cell(row=row, column=2).value = 1
            ws.cell(row=row, column=3).value = 1

    for row in range(2, ws.max_row + 1):
        label = ws.cell(row=row, column=1).value
        nodes, tpn = ws.cell(row=row, column=2).value, ws.cell(row=row, column=3).value
        if not (isinstance(label, str) and label[:1] in IMAGES and isinstance(nodes, int)):
            continue
        ws.cell(row=row, column=4).value = f"=B{row}*C{row}"
        ws.cell(row=row, column=10).value = (
            f'="./scripts/sbatch_ccl_mpi.sh " & B{row} & " " & C{row} & " " & LEFT(A{row}, 1)')
        recs = fill(ws, row, mpi[(label[0], nodes, tpn)])
        for r in recs:
            rows_out.append(["MPI", label[0], nodes, tpn, nodes * tpn, r["time"], r["iters"], r["grid"]])

    wb.save(a.out)
    print(f"wrote {a.out}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sheet", "image", "nodes", "tasks_per_node", "p", "time_s", "iterations", "grid"])
            w.writerows(rows_out)
        print(f"wrote {a.csv} ({len(rows_out)} runs)")

    # Report incomplete configurations
    missing = []
    for img in IMAGES:
        for kind in ("seq", "cuda"):
            if len(dict(other[(kind, img)])) < 5:
                missing.append(f"{kind} {img}: {len(dict(other[(kind, img)]))}/5")
    for (img, n, t), v in sorted(mpi.items()):
        if len(dict(v)) < 5:
            missing.append(f"mpi {img} {n}x{t}: {len(dict(v))}/5")
    if missing:
        print("incomplete:", "; ".join(missing), file=sys.stderr)


if __name__ == "__main__":
    main()
