"""Performance matrix of one level of the t-wise reference set from scoring rows (experiments/twise/score_pipelines.py).

Level L = blocks 1..L of assets/twise/tw3n.json (36 L pipelines). One matrix row per pipeline (design order), one column per
library dataset (assets/twise/library_columns.json, 849 columns), value = accuracy on the score rows, 5 decimals (accuracies on
at most 1,250 score rows differ by >= 0.0008, so no order inside a dataset changes). An empty cell = the pipeline failed there;
BETA fills it from the pipeline's library mean when it builds its library (beta.knowledge.ReferenceLibrary).

Rows of the same (block, dataset), files read in the order given: a later ok row replaces an earlier row (a rerun or a retry after a
failed download wins); an error row never replaces an ok row. Every library dataset must have a row for every block of the level, otherwise nothing is written and the
missing ones are listed: a dataset that was never scored must not become an empty column silently (score it, or pass
--allow-missing to build anyway and report it). Writes <out>/performance_matrix.csv, reference_pipelines.json and SHA256.json.

--onehot ROWS puts the plain one-hot pipeline of assets/twise/onehot.json (every step none, encoding onehot) in place of the
pipeline it names (tw36_10, every step none + PCA), with its scores from its own rows (arm oh1, same scorer and settings, same
merge rule; every library dataset needs a row). tw36_10 is the only block-1 pipeline whose swap keeps every pair of options of any
2 steps covered, which the build checks. The shipped level 1 is built this way:

  python experiments/twise/build_matrix.py --level 1 --rows assets/twise/rows/block1.jsonl \
      --onehot assets/twise/rows/onehot.jsonl --out assets/twise/level1_onehot
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TWISE = ROOT / "assets" / "twise"
ONEHOT = TWISE / "onehot.json"


def merge_rows(files, level, time_limit, arm="tw3n"):
    """{block: {dataset: row}} under the rule of the module docstring, plus the datasets whose error row a later ok row replaced.
    Rows of another arm (the one-hot pipeline's oh1) carry no block and count as block 1."""
    per_block, retried = {}, {}
    for f in files:
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            b = r.get("block") if arm == "tw3n" else 1
            if not (r.get("arm") == arm and b in range(1, level + 1) and r.get("time_limit") == time_limit
                    and r.get("seed", 0) == 0 and r.get("status") in ("ok", "error")):
                continue
            old = per_block.setdefault(b, {}).get(r["dataset"])
            if old is not None and old["status"] == "ok" and r["status"] != "ok":
                continue
            if old is not None and old["status"] != "ok" and r["status"] == "ok":
                retried.setdefault(b, []).append(r["dataset"])
            per_block[b][r["dataset"]] = r
    return per_block, {b: sorted(set(v)) for b, v in retried.items()}


def swap_in(pipes, spec):
    """pipes with spec["replaces"] -> spec["pipeline"] in place; every pair of options of any 2 steps the set uses stays covered."""
    old, new = spec["replaces"], spec["pipeline"]
    assert [p["name"] for p in pipes].count(old) == 1, f"{old} must be in the level once"
    out = [dict(new) if p["name"] == old else p for p in pipes]
    steps = [k for k in new if k != "name"]
    levels = {st: {p[st] for p in pipes} for st in steps}
    need = {(a, x, b, y) for a, b in itertools.combinations(steps, 2) for x in levels[a] for y in levels[b]}
    have = {(a, p[a], b, p[b]) for p in out for a, b in itertools.combinations(steps, 2)}
    assert need <= have, f"2-way pairs lost by the swap: {sorted(need - have)[:5]}"
    return out


def build(files, level, time_limit, out, design_file=TWISE / "tw3n.json", allow_missing=False, onehot_rows=None):
    design = json.loads(Path(design_file).read_text())
    pipes = design["pipelines"][:36 * level]
    assert [p["name"] for p in pipes] == [x for b in design["blocks"][:level] for x in b], "blocks 1..L must lead the design"
    cols = json.loads((TWISE / "library_columns.json").read_text())["columns"]
    did = lambda c: int(c.removeprefix("D_").split(".")[0])  # noqa: E731
    per_block, retried = merge_rows(files, level, time_limit)
    missing = {b: sorted({did(c) for c in cols} - set(per_block.get(b, {}))) for b in range(1, level + 1)}
    if onehot_rows:
        spec = json.loads(ONEHOT.read_text())
        pipes = swap_in(pipes, spec)
        oh_rows, oh_retried = merge_rows(onehot_rows, 1, time_limit, arm=spec["arm"])
        oh = oh_rows.get(1, {})
        missing["onehot"] = sorted({did(c) for c in cols} - set(oh))
    names = [p["name"] for p in pipes]
    missing = {b: m for b, m in missing.items() if m}
    if missing and not allow_missing:
        raise SystemExit(f"library datasets without a row (block: ids): {json.dumps(missing)[:2000]}")
    scores = {}
    for got in list(per_block.values()) + ([oh] if onehot_rows else []):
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
    if onehot_rows:
        summary["onehot"] = {"replaces": spec["replaces"], "pipeline": spec["pipeline"]["name"], "datasets_with_rows": len(oh),
                             "scored": int(back.loc[spec["pipeline"]["name"]].notna().sum()), "replaced_by_retry": oh_retried.get(1, [])}
    (out / "SHA256.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--rows", nargs="+", required=True, help="score_pipelines.py output files (any order)")
    ap.add_argument("--time-limit", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--onehot", nargs="+", help="rows of the plain one-hot pipeline (arm oh1): it replaces tw36_10 (assets/twise/onehot.json)")
    a = ap.parse_args()
    print(json.dumps(build(a.rows, a.level, a.time_limit, a.out, allow_missing=a.allow_missing, onehot_rows=a.onehot), indent=1))
    print("all checks passed")


if __name__ == "__main__":
    main()
