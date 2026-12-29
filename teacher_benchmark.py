"""Rank candidate teachers by how well they pair with a fixed teacher (BioViL-T).

Uses cached embeddings only: no GPU and no training. Run on VALIDATION data, never on test.

Input: one .npz per model, all for the same studies in the same order
    img : [N, d]  image embeddings
    txt : [N, d]  report embeddings (row i of txt is the true match of row i of img)
    ids : [N]     study ids (optional, but strongly recommended: used to check the order)
The dimension d may differ between models.

Example
    python teacher_benchmark.py --anchor biovilt.npz --student exp2_student.npz \
        --candidates cxrclip.npz convirt.npz \
        --labels official_val_pseudo_labels.npy --splits 10 --out results.csv

Any model can be the anchor: --anchor cxrclip.npz --candidates convirt.npz scores CXR-CLIP + ConVIRT.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

KS = (1, 5, 10)
TAUS = np.geomspace(0.005, 1.0, 40)
ALPHAS = np.linspace(0, 1, 21)   # weight on the candidate; 0 = anchor only


# ---------------------------------------------------------------- basics
def load(path):
    f = np.load(path, allow_pickle=False)
    norm = lambda x: x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)
    img, txt = norm(f["img"].astype(np.float64)), norm(f["txt"].astype(np.float64))
    if img.shape != txt.shape:
        raise ValueError(f"{path}: img {img.shape} and txt {txt.shape} differ")
    if not (np.isfinite(img).all() and np.isfinite(txt).all()):
        raise ValueError(f"{path}: contains NaN or infinite values")
    return img, txt, f["ids"].astype(str) if "ids" in f.files else None


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def ranks(s):
    """Rank of the true match (1 = best). Ties count against the model."""
    return (s >= np.diag(s)[:, None]).sum(1)


def hits(i2t, t2i):
    """[N, 6] matrix of 0/1 hits: R@1/5/10 for image-to-text, then text-to-image."""
    cols = [ranks(s) <= k for s in (i2t, t2i) for k in KS]
    return np.stack(cols, 1).astype(float)


def fit_tau(s, idx):
    """Temperature with the lowest InfoNCE on idx, so teachers share one scale."""
    sub = s[np.ix_(idx, idx)]
    loss = [-(np.diag(log_softmax(sub / t)).mean() + np.diag(log_softmax(sub.T / t)).mean())
            for t in TAUS]
    return TAUS[int(np.argmin(loss))]


def calibrated(s, tau):
    return log_softmax(s / tau), log_softmax(s.T / tau)


def fuse(a, b, alpha):
    return tuple((1 - alpha) * x + alpha * y for x, y in zip(a, b))


# ---------------------------------------------------------------- pair measures
def cross_fitted_fusion(sa, sb, folds):
    """Tune temperature and mixing weight on one half, score the other, then swap."""
    n = len(sa)
    fused, alphas = np.zeros((n, 6)), []
    for fit, held in (folds, folds[::-1]):
        a, b = calibrated(sa, fit_tau(sa, fit)), calibrated(sb, fit_tau(sb, fit))
        score = [hits(*fuse(a, b, w))[fit].mean() for w in ALPHAS]
        w = ALPHAS[int(np.argmax(score))]
        fused[held] = hits(*fuse(a, b, w))[held]
        alphas.append(w)
    return fused, float(np.mean(alphas))


def simple_mixes(sa, sb):
    """Two untuned baselines: the average of the raw scores, and an equal mix after scaling."""
    raw = (sa + sb) / 2
    everyone = np.arange(len(sa))
    equal = fuse(calibrated(sa, fit_tau(sa, everyone)), calibrated(sb, fit_tau(sb, everyone)), 0.5)
    return hits(raw, raw.T).mean(), hits(*equal).mean()


def split_stability(sa, sb, best_recall, n_splits):
    """Synergy when the two halves are drawn again n_splits times (percentage points)."""
    out, n = [], len(sa)
    for seed in range(1, n_splits + 1):
        perm = np.random.default_rng(seed).permutation(n)
        fused, _ = cross_fitted_fusion(sa, sb, (perm[: n // 2], perm[n // 2:]))
        out.append(100 * (fused.mean() - best_recall))
    return out


def spearman(x, y):
    def rank(v):
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]     # average rank for ties
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def rescue(cand, base):
    """Of the queries base misses in its top 10, the share cand finds. Mean of both directions."""
    out = []
    for c in (2, 5):
        missed = base[:, c] == 0
        out.append(cand[missed, c].mean() if missed.any() else np.nan)
    return float(np.mean(out))


def boot_ci(diff, rng, n_boot):
    """95% bootstrap interval over studies for a mean paired difference."""
    n = len(diff)
    means = [diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


# ---------------------------------------------------------------- main
def evaluate(anchor, candidates, student=None, labels=None, seed=0, n_boot=2000, n_splits=0, anchor_name="ANCHOR"):
    rng = np.random.default_rng(seed)
    s_anchor = anchor[0] @ anchor[1].T
    n = len(s_anchor)
    perm = rng.permutation(n)
    folds = (perm[: n // 2], perm[n // 2:])
    off = ~np.eye(n, dtype=bool)
    pick = rng.choice(off.sum(), min(500_000, off.sum()), replace=False)

    h_anchor = hits(s_anchor, s_anchor.T)
    h_student = None
    if student is not None:
        s = student[0] @ student[1].T
        h_student = hits(s, s.T)
    sem = None
    if labels is not None:
        lab = labels / np.clip(np.linalg.norm(labels, axis=1, keepdims=True), 1e-8, None)
        sem = (lab @ lab.T)[off][pick]

    def solo(name, s, h):
        row = {"model": name, "mean_recall": h.mean() * 100}
        for j, c in enumerate(f"{d}_R@{k}" for d in ("I2T", "T2I") for k in KS):
            row[c] = h[:, j].mean() * 100
        if h_student is not None:
            row["rescues_student"] = rescue(h, h_student) * 100
        if sem is not None:
            row["semantic_corr"] = spearman(s[off][pick], sem)
        return row

    chance = 100 * np.mean([k / n for k in KS])
    rows = [solo(anchor_name, s_anchor, h_anchor)]
    for name, (img, txt) in candidates.items():
        s = img @ txt.T
        h = hits(s, s.T)
        row = solo(name, s, h)
        fused, alpha = cross_fitted_fusion(s_anchor, s, folds)
        best = h if h.mean() >= h_anchor.mean() else h_anchor
        lo, hi = boot_ci((fused - best).mean(1), rng, n_boot)
        raw_average, equal_mix = simple_mixes(s_anchor, s)
        row.update({
            "pair_recall": fused.mean() * 100,
            "synergy": (fused - best).mean() * 100,
            "synergy_lo": lo * 100, "synergy_hi": hi * 100,
            "candidate_weight": alpha,
            "raw_average": raw_average * 100, "equal_mix": equal_mix * 100,
            "rescues_anchor": rescue(h, h_anchor) * 100,
            "anchor_rescues_it": rescue(h_anchor, h) * 100,
            **({"pair_rescues_student": rescue(fused, h_student) * 100} if h_student is not None else {}),
            "similarity_to_anchor": spearman(s[off][pick], s_anchor[off][pick]),
        })
        for j, c in enumerate(f"pair_{d}_R@{k}" for d in ("I2T", "T2I") for k in KS):
            row[c] = fused[:, j].mean() * 100
        if n_splits:
            syn = split_stability(s_anchor, s, best.mean(), n_splits)
            row.update({"splits_synergy_mean": float(np.mean(syn)), "splits_synergy_min": min(syn),
                        "splits_synergy_max": max(syn)})
        if h.mean() * 100 < 3 * chance:
            row["verdict"] = "CHECK LOADING: close to random"
        elif lo > 0:
            row["verdict"] = "PAIR: better together than the best alone"
        elif boot_ci((h - h_anchor).mean(1), rng, n_boot)[0] > 0 and h.mean() > 1.1 * h_anchor.mean():
            row["verdict"] = "STRONG ALONE: no proven gain from pairing"
        else:
            row["verdict"] = "LOW PRIORITY: no proven gain from pairing"
        rows.append(row)
    order = sorted(rows[1:], key=lambda r: (r["verdict"].startswith("CHECK"), -r["pair_recall"]))
    return [rows[0]] + order


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anchor", required=True)
    p.add_argument("--candidates", nargs="+", required=True)
    p.add_argument("--student")
    p.add_argument("--labels", help=".npy of RadGraph pseudo-labels, same row order")
    p.add_argument("--out", default="teacher_benchmark.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits", type=int, default=0, help="also repeat the tuning on this many random splits")
    a = p.parse_args()

    paths = [a.anchor, *a.candidates] + ([a.student] if a.student else [])
    data = {q: load(q) for q in paths}
    n, ref = len(data[a.anchor][0]), data[a.anchor][2]
    for q, (img, _, ids) in data.items():
        if len(img) != n:
            raise ValueError(f"{q}: {len(img)} studies, anchor has {n}")
        if ids is None or ref is None:
            print(f"warning: no ids to check row order for {q}")
        elif not np.array_equal(ids, ref):
            raise ValueError(f"{q}: study order differs from the anchor")
    labels = np.load(a.labels).astype(float) if a.labels else None
    if labels is not None and len(labels) != n:
        raise ValueError(f"labels: {len(labels)} rows, anchor has {n}")

    names = [Path(q).stem for q in a.candidates]
    if len(set(names)) != len(names):
        raise ValueError("candidate file names must be unique")
    rows = evaluate(data[a.anchor][:2], {m: data[q][:2] for m, q in zip(names, a.candidates)},
                    data[a.student][:2] if a.student else None, labels, a.seed, n_splits=a.splits, anchor_name=Path(a.anchor).stem)

    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"\n{n} studies. Recall values are percentages.\n")
    print(f"{'model':<22}{'alone':>7}{'pair':>7}{'synergy (95% CI)':>24}  verdict")
    for r in rows:
        if "pair_recall" not in r:
            print(f"{r['model']:<22}{r['mean_recall']:>7.1f}")
            continue
        ci = f"{r['synergy']:+.1f} ({r['synergy_lo']:+.1f} to {r['synergy_hi']:+.1f})"
        print(f"{r['model']:<22}{r['mean_recall']:>7.1f}{r['pair_recall']:>7.1f}{ci:>24}  {r['verdict']}")
    print(f"\nFull table: {a.out}")


if __name__ == "__main__":
    main()
