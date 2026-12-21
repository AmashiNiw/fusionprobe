from itertools import combinations

import numpy as np

from .metrics import classification_score, probabilities
from .report import Report, Result, Sample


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


def audit(
    predict_fn,
    inputs,
    targets,
    *,
    task="classification",
    repeats=10,
    seed=0,
    mask="zero",
    strata=None,
    pairwise=False,
    bootstrap=500,
    scores=None,
    metric=None,
    greater_is_better=None,
    dropout=False,
    sample_ids=None,
):
    """Audit aligned held-out arrays or tensors. See README for score conventions."""
    if task not in ("classification", "regression"):
        raise ValueError("Unknown task")
    if not all(isinstance(size, (int, np.integer)) for size in (repeats, bootstrap)):
        raise ValueError("Repeat and bootstrap counts must be integers")
    if repeats < 1 or bootstrap < 1 or len(inputs) < 2:
        raise ValueError(
            "Need positive repeat/bootstrap counts and at least two modalities"
        )
    truth = _numpy(targets)
    if truth.ndim != 1 or truth.size < 2 or not np.isfinite(truth).all():
        raise ValueError("Expected finite vector of at least two targets")
    count = truth.size
    for name, value in inputs.items():
        if not isinstance(name, str) or not name or len(value) != count:
            raise ValueError("Expected named, aligned modalities")
    ids = tuple(map(str, range(count) if sample_ids is None else sample_ids))
    if len(ids) != count or len(set(ids)) != count or not all(ids):
        raise ValueError("Provide one unique sample ID per row")
    classification = task == "classification"
    if scores is not None and (
        not classification or scores not in ("logits", "probabilities")
    ):
        raise ValueError("Specify logits or probabilities for classification only")
    if metric is not None and not callable(metric):
        if not classification or metric not in ("balanced_accuracy", "f1", "auroc"):
            raise ValueError("Unknown metric")
        if metric == "auroc" and scores is None:
            raise ValueError("Specify scores for AUROC")
    if greater_is_better is not None and (
        not callable(metric) or not isinstance(greater_is_better, bool)
    ):
        raise ValueError("Specify a boolean direction only for callable metrics")
    maximize = classification if greater_is_better is None else greater_is_better
    if not isinstance(dropout, bool):
        raise TypeError("dropout must be boolean")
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
            return output, output, np.abs(output - truth.astype(float))
        if output.ndim != 2 or len(output) != count or output.shape[1] < 2:
            raise ValueError("Return a sample by class score matrix")
        if (
            truth.dtype.kind not in "iub"
            or truth.min() < 0
            or truth.max() >= output.shape[1]
        ):
            raise ValueError("Expected zero-based integer class labels")
        if classes is not None and classes != output.shape[1]:
            raise ValueError("Number of classes changed during audit")
        classes = output.shape[1]
        labels = output.argmax(1)
        return output, labels, (labels != truth).astype(float)

    def score(output, loss):
        if metric is None:
            return 1 - loss.mean() if classification else loss.mean()
        value = (
            metric(truth, output)
            if callable(metric)
            else classification_score(truth, output, metric, scores)
        )
        if np.ndim(value) or not np.isfinite(value):
            raise ValueError("Metric must return one finite scalar")
        return float(value)

    raw, original, baseline = evaluate(dict(inputs))
    reference = score(raw, baseline)
    index = np.arange(count)

    def confidence(output):
        return probabilities(output, scores)[index, original]

    if scores:
        initial = confidence(raw)

    def delta(batch):
        output, prediction, loss = evaluate(batch)
        shift = np.abs(confidence(output) - initial) if scores else None
        change = (
            prediction != original if classification else np.abs(prediction - original)
        )
        penalty = (reference - score(output, loss)) * (1 if maximize else -1)
        return penalty, loss - baseline, change, shift

    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(repeats):
        order = index.copy()
        for block in blocks:
            order[block] = rng.permutation(block)
        orders.append(order)

    def shuffle(names):
        for order in orders:
            yield delta({**inputs, **{name: inputs[name][order] for name in names}})

    rows, samples, curves = {}, {}, {}
    for name, value in inputs.items():
        penalties, losses, changes, shifts = zip(*shuffle([name]))
        paired = np.mean(losses, axis=0)
        flips = np.mean(changes, axis=0)
        confidence_shift = np.mean(shifts, axis=0) if scores else None
        interval = (None, None)
        if metric is None:
            sampler = np.random.default_rng([seed, 1])
            draws = [sampler.choice(paired, count).mean() for _ in range(bootstrap)]
            interval = np.quantile(draws, [0.025, 0.975])
        masked = _mask(value, mask)
        if masked.shape != value.shape:
            raise ValueError("Mask must preserve input shape")
        penalty, missing, _, _ = delta({**inputs, name: masked})
        rows[name] = Result(
            np.mean(penalties),
            *interval,
            flips.mean(),
            penalty,
            confidence_shift.mean() if scores else None,
        )
        samples[name] = tuple(
            Sample(
                float(paired[i]),
                float(flips[i]),
                float(missing[i]),
                float(confidence_shift[i]) if scores else None,
            )
            for i in index
        )
        if dropout:
            # Same nested subsets across modalities and checkpoints.
            sampler = np.random.default_rng([seed, 2])
            sizes = sorted({round(count * q / 4) for q in range(1, 4)} - {0, count})
            points = {size: [] for size in sizes}
            for _ in range(repeats):
                order = sampler.permutation(count)
                partial = masked.clone() if hasattr(masked, "clone") else masked.copy()
                partial[:] = value
                for size in sizes:
                    selected = order[:size]
                    partial[selected] = masked[selected]
                    points[size].append(delta({**inputs, name: partial})[0])
            curves[name] = {
                0.0: 0.0,
                **{n / count: float(np.mean(p)) for n, p in points.items()},
                1.0: penalty,
            }

    interactions = {}
    if pairwise:
        for first, second in combinations(inputs, 2):
            joint = np.mean([item[0] for item in shuffle([first, second])])
            interactions[first, second] = (
                joint - rows[first].reliance - rows[second].reliance
            )
    title = (
        getattr(metric, "__name__", type(metric).__name__)
        if callable(metric)
        else metric
    )
    return Report(
        task,
        count,
        reference,
        rows,
        interactions,
        title,
        maximize,
        ids,
        samples,
        curves,
        scores,
    )
