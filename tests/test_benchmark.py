"""Checks on made-up teachers whose behaviour is known in advance. Run: python -m pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import teacher_benchmark as tb  # noqa: E402

N, D = 400, 48


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def teachers():
    """Two complementary teachers (each sees half of the hidden signal), a near-copy and a random model."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(N, D))
    first, second = z[:, : D // 2], z[:, D // 2:]
    noisy = lambda x, s: unit(x + s * rng.normal(size=x.shape))
    a = (noisy(first, 1.3), noisy(first, 1.3))
    return {
        "anchor": a,
        "complementary": (noisy(second, 1.3), noisy(second, 1.3)),
        "copy": (unit(a[0] + 0.002 * rng.normal(size=a[0].shape)), unit(a[1] + 0.002 * rng.normal(size=a[1].shape))),
        "random": (unit(rng.normal(size=(N, 16))), unit(rng.normal(size=(N, 16)))),
    }


@pytest.fixture(scope="module")
def table(teachers):
    rows = tb.evaluate(teachers["anchor"], {k: v for k, v in teachers.items() if k != "anchor"}, n_boot=300, n_splits=2)
    return {r["model"]: r for r in rows}, [r["model"] for r in rows]


def test_ranks_count_ties_as_losses():
    assert tb.ranks(np.array([[0.9, 0.1], [0.5, 0.5]])).tolist() == [1, 2]


def test_worked_example_from_the_documentation():
    a = np.array([[.50, .46, .40], [.45, .44, .43], [.41, .42, .47]])
    b = np.array([[.30, .60, .10], [.10, .80, .20], [.20, .50, .60]])
    correct = lambda s: (s.argmax(1) == np.arange(3)).tolist()
    assert correct(a) == [True, False, True]
    assert correct(b) == [False, True, True]
    assert correct((a + b) / 2) == [False, True, True]            # plain averaging keeps B's mistake
    mixed = (tb.log_softmax(a / 0.02) + tb.log_softmax(b / 0.2)) / 2
    assert correct(mixed) == [True, True, True]                   # scaled mixing fixes both
    assert np.allclose(mixed[0], [-0.95, -1.20, -3.95], atol=0.01)


def test_complementary_teacher_is_ranked_first(table):
    rows, order = table
    assert order[:2] == ["ANCHOR", "complementary"]
    assert rows["complementary"]["synergy_lo"] > 5
    assert rows["complementary"]["splits_synergy_min"] > 5


def test_near_copy_brings_no_real_gain(table):
    row = table[0]["copy"]
    assert abs(row["synergy"]) < 2 and row["similarity_to_anchor"] > 0.98
    assert row["similarity_to_anchor"] > table[0]["complementary"]["similarity_to_anchor"] + 0.5


def test_random_model_is_flagged(table):
    rows, order = table
    assert order[-1] == "random" and rows["random"]["verdict"].startswith("CHECK LOADING")


def test_command_line_and_order_check(teachers, tmp_path):
    ids = np.array([str(i) for i in range(N)])
    for name in ("anchor", "complementary"):
        np.savez(tmp_path / f"{name}.npz", img=teachers[name][0], txt=teachers[name][1], ids=ids)
    np.savez(tmp_path / "shuffled.npz", img=teachers["copy"][0], txt=teachers["copy"][1], ids=ids[::-1])
    run = lambda c: subprocess.run([sys.executable, str(ROOT / "teacher_benchmark.py"), "--anchor", "anchor.npz",
                                    "--candidates", c, "--out", "out.csv"], cwd=tmp_path, capture_output=True, text=True)
    good = run("complementary.npz")
    assert good.returncode == 0, good.stderr
    assert (tmp_path / "out.csv").exists() and "PAIR" in good.stdout
    bad = run("shuffled.npz")
    assert bad.returncode != 0 and "order differs" in bad.stderr


def test_embeddinggemma_shards_merge_in_the_original_order(tmp_path):
    n = 11
    full = np.arange(n * 3, dtype=float).reshape(n, 3)
    ids = np.array([f"study{i}" for i in range(n)])
    parts = []
    for k in range(4):
        rows = np.arange(n)[k::4]
        parts.append(tmp_path / f"part{k}.npz")
        np.savez(parts[-1], img=full[rows], txt=full[rows] + 1, txt_query=full[rows] + 2, ids=ids[rows], rows=rows)
    script = str(ROOT / "exporters" / "export_embeddinggemma.py")
    run = lambda ps: subprocess.run([sys.executable, script, "--merge", *map(str, ps), "--out", str(tmp_path / "all.npz")],
                                    capture_output=True, text=True)
    assert run(reversed(parts)).returncode == 0
    out = np.load(tmp_path / "all.npz")
    assert np.array_equal(out["img"], full) and out["ids"].tolist() == ids.tolist()
    assert run(parts[:3]).returncode != 0
