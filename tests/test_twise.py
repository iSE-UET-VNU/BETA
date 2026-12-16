"""The t-wise reference set (assets/twise): the 180-pipeline design, the library columns, the shipped level-1 reference set
(block 1 with tw36_10 replaced by the plain one-hot pipeline),
and the scripts that score the pipelines, build a level's matrix and train its encoder (experiments/twise)."""
import collections
import hashlib
import itertools
import json
import shutil
import sys
from math import prod
from pathlib import Path

import pandas as pd
import pytest

from beta import BETA
from beta.config import OPERATORS

ROOT = Path(__file__).resolve().parent.parent
TWISE = ROOT / "assets" / "twise"
L1 = TWISE / "level1_onehot"
sys.path.insert(0, str(ROOT / "experiments" / "twise"))
import build_matrix  # noqa: E402
import score_pipelines  # noqa: E402
import train_encoder  # noqa: E402

DESIGN = json.loads((TWISE / "tw3n.json").read_text())
PIPES, BLOCKS = DESIGN["pipelines"], DESIGN["blocks"]
STEPS = list(OPERATORS)
COLS = json.loads((TWISE / "library_columns.json").read_text())["columns"]
IDS = list(dict.fromkeys(int(c.removeprefix("D_").split(".")[0]) for c in COLS))
ONEHOT = json.loads((TWISE / "onehot.json").read_text())
L1_PIPES = [ONEHOT["pipeline"] if p["name"] == ONEHOT["replaces"] else p for p in PIPES[:36]]
L1_NAMES = [p["name"] for p in L1_PIPES]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def _cover(rows, t):
    need = sum(prod(len(OPERATORS[s]) for s in c) for c in itertools.combinations(STEPS, t))
    got = sum(len({tuple(r[s] for s in c) for r in rows}) for c in itertools.combinations(STEPS, t))
    return got, need


def test_design_is_180_valid_distinct_pipelines_in_5_blocks():
    assert len(PIPES) == 180 and len({p["name"] for p in PIPES}) == 180
    assert all(set(p) == {"name", *STEPS} and all(p[s] in OPERATORS[s] for s in STEPS) for p in PIPES)
    assert len({tuple(p[s] for s in STEPS) for p in PIPES}) == 180
    assert [len(b) for b in BLOCKS] == [36] * 5 and sum(BLOCKS, []) == [p["name"] for p in PIPES]
    assert BLOCKS[0] == [f"tw36_{i:02d}" for i in range(36)]


def test_design_coverage_and_balance():
    got, need = _cover(PIPES, 3)
    assert got == need, f"all 180: {got}/{need} three-step option combinations"
    got, need = _cover(PIPES[:36], 2)
    assert got == need, f"block 1: {got}/{need} two-step option combinations"
    f = collections.Counter((p["imputation"], p["scaling"], p["outlier_removal"]) for p in PIPES)
    assert len(f) == 180 and set(f.values()) == {1}
    by = {p["name"]: p for p in PIPES}
    for b in BLOCKS:
        for s in STEPS:
            n = [sum(by[x][s] == o for x in b) for o in OPERATORS[s]]
            assert max(n) - min(n) <= 1, (s, n)


def test_library_columns_hold_848_datasets_and_no_copy():
    assert len(COLS) == 849 and len(IDS) == 848 and "D_40685.1" in COLS  # 40685 is in the library twice
    copies = {int(i) for i in json.loads((TWISE / "copies.json").read_text())["ids"]}
    assert not set(IDS) & copies


def test_level1_assets_are_block_1_with_one_hot_and_match_their_checksums():
    s = json.loads((L1 / "SHA256.json").read_text())
    assert sha(L1 / "performance_matrix.csv") == s["matrix"] and sha(L1 / "reference_pipelines.json") == s["pipelines_json"]
    assert sha(L1 / "similarity_encoder.pt") == s["encoder"]
    assert ONEHOT["replaces"] == "tw36_10" and ONEHOT["pipeline"]["name"] == "tw36_oh"
    assert json.loads((L1 / "reference_pipelines.json").read_text()) == L1_PIPES
    m = pd.read_csv(L1 / "performance_matrix.csv", index_col=0)
    assert list(m.index) == L1_NAMES and list(m.columns) == COLS
    got, need = _cover(L1_PIPES, 2)
    assert got == need, f"level 1 with one-hot: {got}/{need} two-step option combinations"


def test_beta_loads_the_level1_reference_set():
    model = BETA.from_pretrained(kb_dir=L1)
    assert len(model.pipeline_configs) == 36
    assert model.library.metafeatures.shape[0] == 838
    assert set(model.library.performance_matrix.index) == set(L1_NAMES)


@pytest.mark.parametrize("block", [1, 2, 3, 4, 5])
def test_score_pipelines_takes_the_36_of_its_block(block, monkeypatch):
    monkeypatch.setattr(score_pipelines, "DESIGN", TWISE / "tw3n.json", raising=False)
    monkeypatch.setattr(score_pipelines, "BLOCK", block, raising=False)
    got = score_pipelines.load_pipelines()
    assert [p["name"] for p in got] == BLOCKS[block - 1]


def _row(d, status, scores=None, block=1, **kw):
    return {"dataset": d, "seed": 0, "arm": "tw3n", "block": block, "time_limit": 60, "status": status, "scores": scores or {}, **kw}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _full_block(value=0.5):
    return [_row(d, "ok", {n: value for n in BLOCKS[0]}) for d in IDS]


def test_build_matrix_merge_rule(tmp_path):
    a, b, c = IDS[0], IDS[1], IDS[2]
    # a: an error row after an ok row is ignored; b: a later ok row (a rerun) replaces the earlier one;
    # c: an error row replaced by a later ok row (a retry) is reported; rows of another time limit or arm are ignored
    first = _write(tmp_path / "a.jsonl", [r for r in _full_block() if r["dataset"] != c] + [_row(a, "error", error="download")])
    second = _write(tmp_path / "b.jsonl", [
        _row(b, "ok", {n: 0.75 for n in BLOCKS[0]}),
        _row(IDS[3], "ok", {n: 0.1 for n in BLOCKS[0]}, time_limit=30),
        {**_row(IDS[3], "ok", {n: 0.1 for n in BLOCKS[0]}), "arm": "other"},
    ])
    retry_err = _write(tmp_path / "c0.jsonl", [_row(c, "error", error="md5")])
    retry_ok = _write(tmp_path / "c1.jsonl", [_row(c, "ok", {n: 0.9 for n in BLOCKS[0]})])
    s = build_matrix.build([first, second, retry_err, retry_ok], 1, 60, tmp_path / "out")
    m = pd.read_csv(tmp_path / "out" / "performance_matrix.csv", index_col=0)
    assert (m[f"D_{a}"] == 0.5).all() and (m[f"D_{b}"] == 0.75).all() and (m[f"D_{IDS[3]}"] == 0.5).all()
    assert (m[f"D_{c}"] == 0.9).all()
    assert s["replaced_by_retry"] == {1: [c]} and s["missing"] == {}


def test_build_matrix_rounds_to_5_decimals_and_keeps_failed_cells_empty(tmp_path):
    rows = _full_block(0.123456789)
    rows[0] = _row(IDS[0], "ok", {n: 0.123456789 for n in BLOCKS[0][1:]}, errors={BLOCKS[0][0]: "pipeline: failed"})
    build_matrix.build([_write(tmp_path / "r.jsonl", rows)], 1, 60, tmp_path / "out")
    text = (tmp_path / "out" / "performance_matrix.csv").read_text().splitlines()
    assert text[1].split(",")[1] == "" and text[1].split(",")[2] == "0.12346"


def test_build_matrix_refuses_a_dataset_without_rows(tmp_path):
    f = _write(tmp_path / "r.jsonl", _full_block()[1:])
    with pytest.raises(SystemExit, match=str(IDS[0])):
        build_matrix.build([f], 1, 60, tmp_path / "out")
    s = build_matrix.build([f], 1, 60, tmp_path / "out", allow_missing=True)
    assert s["missing"] == {1: [IDS[0]]} and s["datasets_without_any_value"] == 1


def test_build_matrix_level_2_needs_both_blocks(tmp_path):
    b1 = _write(tmp_path / "b1.jsonl", _full_block())
    with pytest.raises(SystemExit):
        build_matrix.build([b1], 2, 60, tmp_path / "out")
    b2 = _write(tmp_path / "b2.jsonl", [_row(d, "ok", {n: 0.25 for n in BLOCKS[1]}, block=2) for d in IDS])
    s = build_matrix.build([b1, b2], 2, 60, tmp_path / "out")
    m = pd.read_csv(tmp_path / "out" / "performance_matrix.csv", index_col=0)
    assert list(m.index) == BLOCKS[0] + BLOCKS[1] and s["pipelines"] == 72
    assert (m.loc[BLOCKS[1]] == 0.25).all().all() and (m.loc[BLOCKS[0]] == 0.5).all().all()


def test_train_encoder_checks_its_inputs_and_records_the_encoder(tmp_path, monkeypatch):
    kb = tmp_path / "level1"
    shutil.copytree(L1, kb)
    (kb / "similarity_encoder.pt").unlink()

    class Stub:
        def save(self, path):
            Path(path).write_bytes(b"stub encoder")

    seen = {}

    def fake_train(meta, perf, seed):
        seen.update(n=len(meta), pipelines=perf.shape[0], seed=seed)
        return Stub()

    monkeypatch.setattr(train_encoder, "train_similarity_encoder", fake_train)
    s = train_encoder.train(kb)
    assert seen == {"n": 838, "pipelines": 36, "seed": 42}
    assert s["encoder"] == hashlib.sha256(b"stub encoder").hexdigest() and s["library"] == 838
    assert json.loads((kb / "SHA256.json").read_text())["encoder"] == s["encoder"]
    m = pd.read_csv(kb / "performance_matrix.csv", index_col=0)
    m.iloc[0, 0] = 0.0
    m.to_csv(kb / "performance_matrix.csv", float_format="%.5f")
    with pytest.raises(AssertionError, match="changed since the build"):
        train_encoder.train(kb)


def test_shipped_rows_rebuild_the_level1_matrix_byte_for_byte(tmp_path):
    s = build_matrix.build([TWISE / "rows" / "block1.jsonl"], 1, 60, tmp_path / "out", onehot_rows=[TWISE / "rows" / "onehot.jsonl"])
    for f in ("performance_matrix.csv", "reference_pipelines.json"):
        assert (tmp_path / "out" / f).read_bytes() == (L1 / f).read_bytes(), f
    assert s["matrix"] == json.loads((L1 / "SHA256.json").read_text())["matrix"]
    assert s["onehot"] == {"replaces": "tw36_10", "pipeline": "tw36_oh", "datasets_with_rows": 848, "scored": 789, "replaced_by_retry": []}
    assert s["replaced_by_retry"] == {1: [747, 813, 814, 882, 1353, 1366, 1370, 1371, 1376, 1465, 1567, 40744]}


def test_one_hot_rows_must_cover_the_library(tmp_path):
    rows = (TWISE / "rows" / "onehot.jsonl").read_text().splitlines()
    (tmp_path / "oh.jsonl").write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(SystemExit, match="onehot"):
        build_matrix.build([TWISE / "rows" / "block1.jsonl"], 1, 60, tmp_path / "out", onehot_rows=[tmp_path / "oh.jsonl"])
    assert not (tmp_path / "out").exists()


def test_a_swap_that_loses_a_two_step_pair_is_refused():
    spec = {**ONEHOT, "replaces": "tw36_00"}
    with pytest.raises(AssertionError, match="2-way pairs lost"):
        build_matrix.swap_in(PIPES[:36], spec)
