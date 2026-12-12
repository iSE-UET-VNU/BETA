"""Performance matrix of one level of the t-wise reference set from scoring rows (experiments/twise/score_pipelines.py).

Level L = blocks 1..L of assets/twise/tw3n.json (36 L pipelines). One matrix row per pipeline (design order), one column per
library dataset (assets/twise/library_columns.json, 849 columns), value = accuracy on the score rows, 5 decimals (accuracies on
at most 1,250 score rows differ by >= 0.0008, so no order inside a dataset changes). An empty cell = the pipeline failed there;
BETA fills it from the pipeline's library mean when it builds its library (beta.knowledge.ReferenceLibrary).

Rows of the same (block, dataset), files read in the order given: a later ok row replaces an earlier row (a rerun or a retry after a
failed download wins); an error row never replaces an ok row. Every library dataset must have a row for every block of the level, otherwise nothing is written and the
missing ones are listed: a dataset that was never scored must not become an empty column silently (score it, or pass
--allow-missing to build anyway and report it). Writes <out>/performance_matrix.csv, reference_pipelines.json and SHA256.json.

  python experiments/twise/build_matrix.py --level 1 --rows results/twise/b1_*.jsonl --out assets/twise/level1
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TWISE = ROOT / "assets" / "twise"


def merge_rows(files, level, time_limit):
    """{block: {dataset: row}} under the rule of the module docstring, plus the datasets whose error row a later ok row replaced."""
    per_block, retried = {}, {}
    for f in files:
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            b = r.get("block")
            if not (r.get("arm") == "tw3n" and b in range(1, level + 1) and r.get("time_limit") == time_limit
                    and r.get("seed", 0) == 0 and r.get("status") in ("ok", "error")):
                continue
            old = per_block.setdefault(b, {}).get(r["dataset"])
            if old is not None and old["status"] == "ok" and r["status"] != "ok":
                continue
            if old is not None and old["status"] != "ok" and r["status"] == "ok":
                retried.setdefault(b, []).append(r["dataset"])
            per_block[b][r["dataset"]] = r
    return per_block, {b: sorted(set(v)) for b, v in retried.items()}


def build(files, level, time_limit, out, design_file=TWISE / "tw3n.json", allow_missing=False):
    design = json.loads(Path(design_file).read_text())
    pipes = design["pipelines"][:36 * level]
    assert [p["name"] for p in pipes] == [x for b in design["blocks"][:level] for x in b], "blocks 1..L must lead the design"
    names = [p["name"] for p in pipes]
    cols = json.loads((TWISE / "library_columns.json").read_text())["columns"]
    did = lambda c: int(c.removeprefix("D_").split(".")[0])  # noqa: E731
    per_block, retried = merge_rows(files, level, time_limit)
    missing = {b: sorted({did(c) for c in cols} - set(per_block.get(b, {}))) for b in range(1, level + 1)}
    missing = {b: m for b, m in missing.items() if m}
    if missing and not allow_missing:
        raise SystemExit(f"library datasets without a row (block: ids): {json.dumps(missing)[:2000]}")
    scores = {}
    for got in per_block.values():
        for d, r in got.items():
            scores.setdefault(d, {}).update(r.get("scores") or {})
    m = pd.DataFrame([[scores.get(did(c), {}).get(n, float("nan")) for c in cols] for n in names], index=names, columns=cols)
    m.index.name = "pipeline"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "performance_matrix.csv", float_format="%.5f")
    (out / "reference_pipelines.json").write_text(json.dumps(pipes, indent=1) + "\n")
    back = pd.read_csv(out / "performance_matrix.csv", index_col=0)
    assert list(back.index) == names and list(back.columns) == cols
    assert (back - m).abs().max().max() <= 5e-6 + 1e-12, "rounding moved a value by more than 0.000005"
    assert not back.isna().all(axis=1).any(), "a pipeline has no value at all"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    summary = {"level": level, "blocks": list(range(1, level + 1)), "time_limit": time_limit, "pipelines": len(names),
               "datasets_with_rows_per_block": {b: len(v) for b, v in sorted(per_block.items())}, "missing": missing,
               "replaced_by_retry": retried, "empty_cells_pct": round(100 * float(back.isna().to_numpy().mean()), 2),
               "datasets_without_any_value": int(back.isna().all(axis=0).sum()),
               "matrix": sha(out / "performance_matrix.csv"), "pipelines_json": sha(out / "reference_pipelines.json")}
    (out / "SHA256.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--rows", nargs="+", required=True, help="score_pipelines.py output files (any order)")
    ap.add_argument("--time-limit", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    print(json.dumps(build(a.rows, a.level, a.time_limit, a.out, allow_missing=a.allow_missing), indent=1))
    print("all checks passed")


if __name__ == "__main__":
    main()
