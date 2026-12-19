"""BETA-OSM step 2: the beta-osmmf-* rows -> kb/assets_osm/{library_metafeatures_osm.csv, encoder_tw36osm.pt, manifest_osm.json,
report_osm.json}. Run once, in the locked environment (Python 3.11, torch 2.9.1+cpu), with BETA_SRC = the bundle with the fixed
beta/ files (bundle/ of kaggle_runs):

  BETA_SRC=<kaggle_runs>/bundle python -I kb/osm/build_osm_assets.py --rows out/beta-osmmf-*/results/libmf/*.jsonl

Checks (any failure stops before a file is written): every row was computed with ONE beta/metafeatures.py, the same file as the
bundle's; the table has the OpenML table's 107 columns in its order; ReferenceLibrary.build keeps 838 library datasets (the count of
tw36oh); every library dataset of the matrix that the OpenML table had is present here too. The encoder is trained once with
train_nl.py's call (train_similarity_encoder(lib.metafeatures, lib.performance_matrix_imputed, seed=42)) and loaded back."""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KB = HERE.parent
SRC = Path(os.environ.get("BETA_SRC", KB.parent / "bundle"))
sys.path.insert(0, str(SRC))
import pandas as pd  # noqa: E402
from beta.config import DEFAULT_METAFEATURES  # noqa: E402
from beta.knowledge import ReferenceLibrary  # noqa: E402
from beta.similarity import SimilarityEncoder, train_similarity_encoder  # noqa: E402


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


OSF_COMPLETE = ['NumberOfInstances', 'NumberOfFeatures', 'NumberOfNumericFeatures', 'NumberOfSymbolicFeatures', 'NumberOfBinaryFeatures', 'PercentageOfNumericFeatures', 'PercentageOfSymbolicFeatures', 'PercentageOfBinaryFeatures', 'Dimensionality', 'NumberOfMissingValues', 'NumberOfInstancesWithMissingValues', 'PercentageOfMissingValues', 'PercentageOfInstancesWithMissingValues', 'NumberOfClasses', 'MajorityClassSize', 'MinorityClassSize', 'MajorityClassPercentage', 'MinorityClassPercentage', 'MaxNominalAttDistinctValues', 'MinNominalAttDistinctValues', 'MeanNominalAttDistinctValues', 'StdvNominalAttDistinctValues', 'AutoCorrelation', 'ClassEntropy']
OSF_NUMERIC = ['MeanMeansOfNumericAtts', 'MinMeansOfNumericAtts', 'MaxMeansOfNumericAtts', 'Quartile1MeansOfNumericAtts', 'Quartile2MeansOfNumericAtts', 'Quartile3MeansOfNumericAtts', 'MeanStdDevOfNumericAtts', 'MinStdDevOfNumericAtts', 'MaxStdDevOfNumericAtts', 'Quartile1StdDevOfNumericAtts', 'Quartile2StdDevOfNumericAtts', 'Quartile3StdDevOfNumericAtts', 'MeanKurtosisOfNumericAtts', 'Quartile1KurtosisOfNumericAtts', 'Quartile3KurtosisOfNumericAtts', 'MeanSkewnessOfNumericAtts', 'Quartile3SkewnessOfNumericAtts']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True, help="beta-osmmf result files (shell globs ok)")
    ap.add_argument("--assets-oh", default=str(KB / "assets_oh"))
    ap.add_argument("--out", default=str(KB / "assets_osm"))
    ap.add_argument("--feature-set", default="all", choices=["all", "osf"], help="osf: the 41 features of PROTOCOL_osf (24 complete + 17 numeric-attribute statistics; NaN there = no numeric column -> column minimum)")
    ap.add_argument("--allow-lost", type=int, default=0, help="library datasets allowed to have no computed meta-features (they leave the library)")
    a = ap.parse_args()
    paths = sorted({p for g in a.rows for p in glob.glob(g)})
    assert paths, "no row files"
    rows = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("arm") == "libmf" and r.get("status") in ("ok", "error"):
                    d = int(r["dataset"])  # an ok row wins over an error row from any attempt (out/<slug>.attemptN sorts after out/<slug>)
                    if d not in rows or r["status"] == "ok" or rows[d]["status"] != "ok":
                        rows[d] = r
    mf_py = {r.get("metafeatures_py_sha256") for r in rows.values() if r["status"] == "ok"}
    bundle_mf_py = sha(SRC / "beta" / "metafeatures.py")
    assert mf_py == {bundle_mf_py}, f"rows used beta/metafeatures.py {mf_py}, the bundle has {bundle_mf_py}"
    ok = {d: r["meta"] for d, r in rows.items() if r["status"] == "ok"}
    failed = {d: r.get("why") for d, r in rows.items() if r["status"] != "ok"}
    openml = pd.read_csv(DEFAULT_METAFEATURES, index_col=0)
    cols = list(openml.columns)
    table = pd.DataFrame.from_dict(ok, orient="index")
    extra = sorted(set(table.columns) - set(cols))
    assert not extra, f"columns the OpenML table does not have: {extra}"
    table = table.reindex(columns=cols).sort_index()
    table.index.name = None
    if a.feature_set == "osf":
        table = table[OSF_COMPLETE + OSF_NUMERIC]
        for c in OSF_NUMERIC:  # NaN iff the dataset has no numeric column: the "not applicable" value is the column minimum, not the mean
            table[c] = table[c].fillna(table[c].min())
        assert not table.isna().any().any(), "osf table still has NaN"
        cols = list(table.columns)
    A = Path(a.assets_oh)
    perf = pd.read_csv(A / "performance_matrix_tw36oh.csv", index_col=0)
    configs = json.loads((A / "reference_pipelines_tw36oh.json").read_text())
    assert sha(A / "performance_matrix_tw36oh.csv") == json.loads((A / "manifest.json").read_text())["tw36oh"]["matrix_sha256"]
    lib_old = ReferenceLibrary.build(perf, openml)
    lib = ReferenceLibrary.build(perf, table)
    lost = sorted(set(lib_old.metafeatures.index) - set(lib.metafeatures.index))
    print(f"library {len(lib.metafeatures)} datasets; lost vs the OpenML table ({len(lost)}): {lost[:30]}", flush=True)
    extra = sorted(set(lib.metafeatures.index) - set(lib_old.metafeatures.index))  # matrix datasets the OpenML table has no row for, but libmf computed
    print(f"datasets gained vs the OpenML table ({len(extra)}): {extra[:30]}", flush=True)
    assert len(lost) <= a.allow_lost and len(lib.metafeatures) == len(lib_old.metafeatures) - len(lost) + len(extra), \
        f"{len(lost)} library datasets have no computed meta-features (allowed: --allow-lost {a.allow_lost}): {lost[:30]}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mf_path = out / "library_metafeatures_osm.csv"
    table.to_csv(mf_path)
    t0 = time.time()
    enc = train_similarity_encoder(lib.metafeatures, lib.performance_matrix_imputed, seed=42)
    enc_path = out / "encoder_tw36osm.pt"
    enc.save(str(enc_path))
    back = SimilarityEncoder.load(str(enc_path))
    assert int(back.input_dim) == lib.metafeatures_scaled.shape[1], (back.input_dim, lib.metafeatures_scaled.shape)
    t_s = table.copy(); t_s.index = t_s.index.astype(str)  # the library index is the matrix's str ids
    lib_ids = [str(i) for i in lib.metafeatures.index]
    dropped = [c for c in cols if c not in set(lib.metafeatures.columns) or t_s.loc[lib_ids, c].isna().all()]
    report = {"rows_files": len(paths), "datasets_with_rows": len(rows), "computed": len(ok), "failed": len(failed),
              "failed_ids": dict(list(sorted(failed.items()))[:80]), "library_kept": len(lib.metafeatures), "library_lost": lost,
              "encoder_input_dim": int(back.input_dim), "all_nan_in_library_columns": dropped,
              "nan_share_max": float(t_s.loc[lib_ids].isna().mean().max()),
              "encoder_train_seconds": round(time.time() - t0, 1)}
    manifest = {"tw36osm": {"library": len(lib.metafeatures), "matrix_sha256": sha(A / "performance_matrix_tw36oh.csv"),
                            "metafeatures_sha256": sha(mf_path), "encoder_sha256": sha(enc_path),
                            "metafeatures_py_sha256": bundle_mf_py, "built": time.strftime("%Y-%m-%d %H:%M:%S")}}
    (out / "manifest_osm.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "report_osm.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({**report, "failed_ids": len(report["failed_ids"])}, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
