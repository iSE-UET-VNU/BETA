"""Train BETA's similarity encoder for one built level of the t-wise reference set (experiments/twise/build_matrix.py output).

Same steps as the encoder of the shipped reference set: ReferenceLibrary.build (the evaluation datasets held out, empty cells
filled with the pipeline's library mean), the library's meta-features (assets/dataset_metafeatures.csv), and
beta.similarity.train_similarity_encoder with seed 42. The library must hold the 838 library datasets that have meta-features,
and none of the copies of an evaluation dataset (assets/twise/copies.json). Writes <kb>/similarity_encoder.pt and adds its
SHA-256 to <kb>/SHA256.json. Takes about 5 minutes on a CPU.

  python experiments/twise/train_encoder.py --kb assets/twise/level2
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from beta.config import DEFAULT_METAFEATURES  # noqa: E402
from beta.knowledge import ReferenceLibrary  # noqa: E402
from beta.similarity import train_similarity_encoder  # noqa: E402

TWISE = ROOT / "assets" / "twise"
LIBRARY_SIZE = 838
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def train(kb, seed=42):
    kb = Path(kb)
    mat, ref, summ = kb / "performance_matrix.csv", kb / "reference_pipelines.json", kb / "SHA256.json"
    summary = json.loads(summ.read_text())
    assert sha(mat) == summary["matrix"] and sha(ref) == summary["pipelines_json"], "matrix or pipelines changed since the build"
    perf = pd.read_csv(mat, index_col=0)
    names = [c["name"] for c in json.loads(ref.read_text())]
    assert list(perf.index) == names, "matrix rows must be the reference pipelines, in order"
    lib = ReferenceLibrary.build(perf, pd.read_csv(DEFAULT_METAFEATURES, index_col=0))
    assert len(lib.metafeatures) == LIBRARY_SIZE, f"library holds {len(lib.metafeatures)} datasets, expected {LIBRARY_SIZE}"
    copies = {str(i) for i in json.loads((TWISE / "copies.json").read_text())["ids"]}
    left = {c.split("_")[-1].split(".")[0] for c in lib.performance_matrix.columns} & copies
    assert not left, f"copies of evaluation datasets in the library: {sorted(left)}"
    t0 = time.time()
    enc = train_similarity_encoder(lib.metafeatures, lib.performance_matrix_imputed, seed=seed)
    f = kb / "similarity_encoder.pt"
    enc.save(str(f))
    summary.update(encoder=sha(f), encoder_seed=seed, library=len(lib.metafeatures), encoder_seconds=round(time.time() - t0, 1))
    summ.write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", type=Path, required=True, help="folder written by build_matrix.py")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    s = train(a.kb, a.seed)
    print(f"encoder {s['encoder'][:12]} library {s['library']} {s['encoder_seconds']:.0f} s")
    print("all checks passed")


if __name__ == "__main__":
    main()
