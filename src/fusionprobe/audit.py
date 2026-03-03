from itertools import combinations

import numpy as np

from .report import Report, Result


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _mask(value, mode):
    if callable(mode):
        return mode(value)
    if mode == "zero":
        return value * 0
    if mode == "mean":
        return value * 0 + value.mean(0)
    raise ValueError("mask must be zero, mean or a callable")


def audit(predict_fn, inputs, targets, *, task="classification", repeats=10,
          seed=0, mask="zero", strata=None, pairwise=False, bootstrap=500):
    """Audit aligned held-out arrays or tensors. See README for score conventions."""
    if task not in ("classification", "regression"):
        raise ValueError("Unknown task")
    if not all(isinstance(size, (int, np.integer)) for size in (repeats, bootstrap)):
        raise ValueError("Repeat and bootstrap counts must be integers")
    if repeats < 1 or bootstrap < 1 or len(inputs) < 2:
        raise ValueError("Need positive repeat/bootstrap counts and at least two modalities")
    truth = _numpy(targets)
    if truth.ndim != 1 or truth.size < 2 or not np.isfinite(truth).all():
        raise ValueError("Expected finite vector of at least two targets")
    count = truth.size
    for name, value in inputs.items():
        if not isinstance(name, str) or not name or len(value) != count:
            raise ValueError("Expected named, aligned modalities")
    groups = np.zeros(count) if strata is None else _numpy(strata)
    if groups.shape != truth.shape:
        raise ValueError("Provide one stratum per sample")
    if groups.dtype.kind in "fc" and not np.isfinite(groups).all():
        raise ValueError("Strata must be finite")
    _, codes = np.unique(groups, return_inverse=True)
    blocks = [np.flatnonzero(codes == code) for code in np.unique(codes)]
    if max(map(len, blocks)) < 2:
        raise ValueError("No exchangeable samples within strata")

    classes = None

    def evaluate(batch):
        nonlocal classes
        output = _numpy(predict_fn(batch)).astype(float)
        if not np.isfinite(output).all():
            raise ValueError("Non-finite predictions")
        if task == "regression":
            if output.shape != truth.shape:
                raise ValueError("Return one scalar per row")
            return output, np.abs(output - truth.astype(float))
        if output.ndim != 2 or len(output) != count or output.shape[1] < 2:
            raise ValueError("Return a sample by class score matrix")
        if truth.dtype.kind not in "iub" or truth.min() < 0 or truth.max() >= output.shape[1]:
            raise ValueError("Expected zero-based integer class labels")
        if classes is not None and classes != output.shape[1]:
            raise ValueError("Number of classes changed during audit")
        classes = output.shape[1]
        labels = output.argmax(1)
        return labels, (labels != truth).astype(float)

    original, baseline = evaluate(dict(inputs))

    def delta(batch):
        prediction, loss = evaluate(batch)
        change = (prediction != original if task == "classification"
                  else np.abs(prediction - original))
        return loss - baseline, change.mean()

    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(repeats):
        order = np.arange(count)
        for block in blocks:
            order[block] = rng.permutation(block)
        orders.append(order)

    def shuffle(names):
        for order in orders:
            batch = dict(inputs)
            for name in names:
                batch[name] = inputs[name][order]
            yield delta(batch)

    rows = {}
    for name, value in inputs.items():
        losses, changes = zip(*shuffle([name]))
        paired = np.mean(losses, axis=0)
        sampler = np.random.default_rng([seed, 1])
        draws = [sampler.choice(paired, count).mean() for _ in range(bootstrap)]
        interval = np.quantile(draws, [0.025, 0.975])
        masked = _mask(value, mask)
        if masked.shape != value.shape:
            raise ValueError("Mask must preserve input shape")
        missing, _ = delta({**inputs, name: masked})
        rows[name] = Result(paired.mean(), *interval, np.mean(changes), missing.mean())

    interactions = {}
    if pairwise:
        for first, second in combinations(inputs, 2):
            joint = np.mean([loss for loss, _ in shuffle([first, second])])
            interactions[first, second] = joint - rows[first].reliance - rows[second].reliance
    score = 1 - baseline.mean() if task == "classification" else baseline.mean()
    return Report(task, count, score, rows, interactions)
