"""Runner notebooks for BETA-OSM (2026-12-17, kb/osm/run_osm.py; professor items 2 and 3), built exactly like oh_notebook.py
(clean_notebook's evp notebook: zlib-embedded files, SHA-256 checked, written to /tmp/cln; the fixed beta/transfer.py and
beta/metafeatures.py of bundle/ copied over /tmp/src/beta/ before the script starts, SHA-256 checked):
  beta-osmmf-sNN  -> kb/osm/libmf_osm.py: the library's meta-features with beta.metafeatures.compute_metafeatures (step 1)
  beta-osmbuild   -> kb/osm/build_slice_osm.py: the meta-feature table + encoder from step 1's rows (step 2)
  beta-osm-<dataset>-s01234 -> kb/osm/run_osm.py --variants OSM: BETA-OSM on one evaluation dataset, 5 seeds (step 3)
Assets of step 3: kb/assets_osm (built by kb/osm/build_osm_assets.py from step 1's rows) + kb/assets_oh (matrix, pipelines)."""
import hashlib
import os
from pathlib import Path

import clean_notebook as C

HERE = Path(__file__).resolve().parent
OVERLAY = {n: HERE.parent / "bundle" / "beta" / n for n in ("transfer.py", "metafeatures.py")}


def files(kind: str) -> tuple:
    O = HERE / "osm"
    if kind == "osmmf":
        return {"libmf_osm.py": O / "libmf_osm.py", "score_tw.py": HERE / "tw" / "score_tw.py", "tw36.json": HERE / "tw" / "tw36.json",
                "beta__transfer.py": OVERLAY["transfer.py"], "beta__metafeatures.py": OVERLAY["metafeatures.py"]}, "libmf_osm.py"
    A = Path(os.environ.get("BETA_OH_ASSETS") or HERE / "assets_oh")
    if kind == "osmbuild":  # step 2 on Kaggle: build_osm_assets.py on step 1's rows (kb/assets_osm_input/libmf_rows.jsonl)
        I = Path(os.environ.get("BETA_OSM_INPUT") or HERE / "assets_osm_input")
        return {"build_slice_osm.py": O / "build_slice_osm.py", "build_osm_assets.py": O / "build_osm_assets.py",
                "libmf_rows.jsonl": I / "libmf_rows.jsonl",
                "performance_matrix_tw36oh.csv": A / "performance_matrix_tw36oh.csv",
                "reference_pipelines_tw36oh.json": A / "reference_pipelines_tw36oh.json", "manifest.json": A / "manifest.json",
                "beta__transfer.py": OVERLAY["transfer.py"], "beta__metafeatures.py": OVERLAY["metafeatures.py"]}, "build_slice_osm.py"
    if kind == "odf":  # ODF: OHE + P_default in Eq. 14, OpenML meta-features, the original encoder (kb/osm/run_odf.py)
        return {"run_odf.py": O / "run_odf.py", "run_oh.py": HERE / "oh" / "run_oh.py", "run_dev.py": HERE / "run_dev.py",
                "run_fallback.py": C.FALLBACK, "score_tw.py": HERE / "tw" / "score_tw.py",
                "performance_matrix_tw36oh.csv": A / "performance_matrix_tw36oh.csv",
                "reference_pipelines_tw36oh.json": A / "reference_pipelines_tw36oh.json", "encoder_tw36oh.pt": A / "encoder_tw36oh.pt",
                "manifest.json": A / "manifest.json",
                "beta__transfer.py": OVERLAY["transfer.py"], "beta__metafeatures.py": OVERLAY["metafeatures.py"]}, "run_odf.py"
    if kind == "osf":
        S = Path(os.environ.get("BETA_OSF_ASSETS") or HERE / "assets_osf")
        return {"run_osf.py": O / "run_osf.py", "run_oh.py": HERE / "oh" / "run_oh.py", "run_dev.py": HERE / "run_dev.py",
                "run_fallback.py": C.FALLBACK, "score_tw.py": HERE / "tw" / "score_tw.py",
                "performance_matrix_tw36oh.csv": A / "performance_matrix_tw36oh.csv",
                "reference_pipelines_tw36oh.json": A / "reference_pipelines_tw36oh.json", "encoder_tw36oh.pt": A / "encoder_tw36oh.pt",
                "manifest.json": A / "manifest.json",
                "library_metafeatures_osm.csv": S / "library_metafeatures_osm.csv", "encoder_tw36osm.pt": S / "encoder_tw36osm.pt",
                "manifest_osm.json": S / "manifest_osm.json",
                "beta__transfer.py": OVERLAY["transfer.py"], "beta__metafeatures.py": OVERLAY["metafeatures.py"]}, "run_osf.py"
    S = Path(os.environ.get("BETA_OSM_ASSETS") or HERE / "assets_osm")
    return {"run_osm.py": O / "run_osm.py", "run_oh.py": HERE / "oh" / "run_oh.py", "run_dev.py": HERE / "run_dev.py",
            "run_fallback.py": C.FALLBACK, "score_tw.py": HERE / "tw" / "score_tw.py",
            "performance_matrix_tw36oh.csv": A / "performance_matrix_tw36oh.csv",
            "reference_pipelines_tw36oh.json": A / "reference_pipelines_tw36oh.json", "encoder_tw36oh.pt": A / "encoder_tw36oh.pt",
            "manifest.json": A / "manifest.json",
            "library_metafeatures_osm.csv": S / "library_metafeatures_osm.csv", "encoder_tw36osm.pt": S / "encoder_tw36osm.pt",
            "manifest_osm.json": S / "manifest_osm.json",
            "beta__transfer.py": OVERLAY["transfer.py"], "beta__metafeatures.py": OVERLAY["metafeatures.py"]}, "run_osm.py"


def notebook(slice_name: str, run_args: list, files_: dict, prior_rows: str = "", kind: str = "osm") -> dict:
    assert kind in ("osm", "osmmf", "osmbuild", "odf", "osf"), kind
    paths, script = files(kind)
    orig = C.files_for
    C.files_for = lambda _kind: (paths, script, {})
    try:
        nb = C.notebook(slice_name, run_args, files_, prior_rows=prior_rows, kind="evp")
    finally:
        C.files_for = orig
    lines = "".join(nb["cells"][3]["source"]).split("\n")
    last = max(i for i, l in enumerate(lines) if l.startswith('open("/tmp/cln/'))
    copy = []
    for n, p in OVERLAY.items():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        copy += [f'shutil.copyfile("/tmp/cln/beta__{n}", "/tmp/src/beta/{n}")',
                 f'assert hashlib.sha256(open("/tmp/src/beta/{n}", "rb").read()).hexdigest() == {h!r}, "overlay {n}"']
    copy = ["import shutil"] + copy + ['print("overlay: fixed beta/transfer.py + beta/metafeatures.py copied into /tmp/src")']
    lines[last + 1:last + 1] = copy
    nb["cells"][3]["source"] = "\n".join(lines).splitlines(True)
    return nb
