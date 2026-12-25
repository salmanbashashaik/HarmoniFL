"""Synthetic fixtures only. Fixed tree of label-feature marginals using OpenDP.

One first stay per patient per site. Three public edges contribute three
unit increments under add/remove adjacency. No data-dependent edge selection.
The measurement covers only the local vector, excluding validation, the site
roster, repeated releases and multiple sites for the same person.
"""
import math
import time

import numpy as np
import opendp.prelude as dp
from scipy.special import expit
from sklearn.metrics import roc_auc_score

BINS = {"age": (40, 60, 80), "heart_rate_mean": (60, 90, 120), "glucose_mean": (80, 120, 180)}


def encode(frame):
    columns = []
    for key, edges in BINS.items():
        x = frame[key].to_numpy(dtype=float)
        columns.append(np.where(np.isfinite(x), np.digitize(x, edges), 4))
    return np.column_stack([*columns, frame.label.to_numpy()]).astype(int)


def release(frame, hospital, epsilon, ledger, seed=0, size=512):
    if not math.isfinite(epsilon) or epsilon <= 0 or size < 1:
        raise ValueError("Require positive public epsilon and sample size")
    if frame.person_id.isna().any() or frame.person_id.duplicated().any() or not frame.label.isin([0, 1]).all():
        raise ValueError("Expect one labelled row per patient")
    data = encode(frame)
    counts = np.stack([np.bincount(5 * data[:, -1] + data[:, j], minlength=10) for j in range(len(BINS))])
    dp.enable_features("contrib")
    noise = dp.m.make_laplace(dp.vector_domain(dp.atom_domain(T=int), size=counts.size),
                              dp.l1_distance(T=int), scale=len(BINS) / epsilon)
    bound = noise.map(len(BINS))
    noisy = np.array(noise(counts.ravel().tolist())).reshape(len(BINS), 2, 5)
    freq = np.maximum(noisy, 0).astype(float) + .5
    rng = np.random.default_rng(seed)  # post-processing only
    labels = rng.choice(2, size=size, p=freq.sum((0, 2)) / freq.sum())
    generated = np.empty((size, len(BINS) + 1), dtype=np.uint8)
    generated[:, -1] = labels
    for j, table in enumerate(freq):
        for label in (0, 1):
            p = table[label] / table[label].sum()
            mask = labels == label
            generated[mask, j] = rng.choice(5, size=mask.sum(), p=p)
    ledger.append("synthetic_release", hospital=str(hospital), epsilon=bound, delta=0,
                  mechanism="OpenDP discrete Laplace, fixed label tree", adjacency="add/remove one first stay",
                  output_rows=size, bytes_up=generated.nbytes)
    return generated


def design(a):
    return np.column_stack([np.ones(len(a)), np.eye(5)[a[:, :-1]].reshape(len(a), -1)]), a[:, -1]


def fit(parts, rounds):
    arrays = [design(a) for a in parts]
    w = np.zeros(arrays[0][0].shape[1])
    for _ in range(rounds):
        # Two local steps before sample-weighted averaging.
        updates = []
        for x, y in arrays:
            local = w.copy()
            for _ in range(2):
                local -= .2 * x.T @ (expit(x @ local) - y) / len(y)
            updates.append(local)
        w = np.average(updates, axis=0, weights=[len(a) for a in parts])
    return w


def compare(frames, ledger, epsilon=1., rounds=20, seed=0):
    """Compare on one fixed synthetic evaluation split. Count upload payload only."""
    train = {k: v[v.person_id % 5 != 0] for k, v in frames.items()}
    if not train or rounds < 1 or any(v.empty for v in train.values()):
        raise ValueError("Require training rows at every site and positive rounds")
    test = np.vstack([encode(v[v.person_id % 5 == 0]) for v in frames.values()])
    x, y = design(test)
    if len(np.unique(y)) != 2:
        raise ValueError("Test AUROC requires two classes")
    result = []
    for method in ("central", "federated", "synthetic"):
        start = time.perf_counter()
        if method == "synthetic":
            parts = [release(v, k, epsilon, ledger, seed + i) for i, (k, v) in enumerate(train.items())]
        else:
            parts = [encode(v).astype(np.uint8) for v in train.values()]
        w = fit(parts if method == "federated" else [np.vstack(parts)], rounds)
        payload = rounds * len(parts) * w.nbytes if method == "federated" else sum(p.nbytes for p in parts)
        result.append(dict(experiment=method, seed=seed, auroc=float(roc_auc_score(y, x @ w)),
                           bytes_up=payload, seconds=time.perf_counter() - start,
                           epsilon_max=epsilon if method == "synthetic" else None))
        ledger.append("benchmark", method=method, synthetic_fixture=True, bytes_up=payload)
    return result


if __name__ == "__main__":
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .experiments import prepare
    from .ledger import Ledger
    from .synth import SynthConfig

    with TemporaryDirectory() as tmp:
        config = SynthConfig(seed=3, regions={"Midwest": 2, "South": 2, "West": 1},
                             n_unknown_region=0, stays_per_hospital=(150, 250))
        _, gates, frames, _ = prepare(Path(tmp), config)
        local = {k: f for k, f in frames["first"].items() if gates[k]["passed"]}
        log = Ledger(Path("runs/synthetic_arm/ledger.jsonl"))
        print(json.dumps({"rows": compare(local, log), "gate_excluded": [k for k in gates if k not in local],
                          "dq": gates}, indent=2))
