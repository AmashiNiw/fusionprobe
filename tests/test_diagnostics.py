import numpy as np
import pytest

import fusionprobe as fp

y = np.arange(40) % 2
data = {"image": y, "text": y.copy()}


def predict(x):
    p = np.where(x["image"] == x["text"], 0.99, 0.51)
    positive = np.where(x["image"], p, 1 - p)
    return np.column_stack((1 - positive, positive))


def run(**kw):
    return fp.audit(predict, data, y, bootstrap=30, **kw)


def test_confidence_without_label_changes():
    report = run(scores="probabilities")
    text = report.results["text"]
    assert text.reliance == text.sensitivity == 0
    assert text.confidence_shift == pytest.approx(
        0.48 * report.results["image"].sensitivity
    )
    assert report.results["image"].confidence_shift == pytest.approx(
        0.5 * report.results["image"].sensitivity
    )
    other = fp.audit(lambda x: np.log(predict(x)) + 1000, data, y, scores="logits")
    assert other.results["text"].confidence_shift == pytest.approx(
        text.confidence_shift
    )
    assert run().results["image"].confidence_shift is None


@pytest.mark.parametrize(
    "metric, expected", [("auroc", 0.5), ("f1", 2 / 3), ("balanced_accuracy", 0.5)]
)
def test_metrics(metric, expected):
    def classifier(x):
        return np.column_stack((1 - x["image"], x["image"]))

    report = fp.audit(
        classifier, data, y, scores="probabilities", metric=metric, dropout=True
    )
    assert report.baseline == 1
    assert report.results["image"].masked_loss == pytest.approx(expected)
    assert report.curves["image"][1] == pytest.approx(expected)
    assert report.results["image"].low is None


def test_callable_minimize():
    def brier(truth, raw):
        return np.mean((truth - raw[:, 1]) ** 2)

    report = run(metric=brier, greater_is_better=False, pairwise=True)
    assert report.baseline == pytest.approx(0.0001)
    assert report.results["text"].reliance > 0
    assert report.metric_name == "brier"
    assert report.interactions["image", "text"] > 0
    assert all(row.error_change == 0 for row in report.per_sample["text"])


def test_curves_and_rows():
    report = run(dropout=True, scores="probabilities")
    assert run(dropout=True, scores="probabilities") == report
    for name, curve in report.curves.items():
        assert list(curve) == [0, 0.25, 0.5, 0.75, 1]
        assert curve[0] == 0
        result = report.results[name]
        assert curve[1] == result.masked_loss
        samples = report.per_sample[name]
        assert np.mean([s.error_change for s in samples]) == pytest.approx(
            result.reliance
        )
        assert np.mean([s.masked_error_change for s in samples]) == pytest.approx(
            result.masked_loss
        )
    assert np.array_equal(data["text"], y)


def test_regression():
    report = fp.audit(
        lambda x: x["image"],
        data,
        y,
        task="regression",
        metric=lambda truth, p: np.mean((p - truth) ** 2),
        dropout=True,
    )
    assert report.curves["image"][1] == 0.5
    assert report.results["image"].confidence_shift is None
    assert report.per_sample["image"][1].masked_error_change == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scores": "bad"},
        {"metric": "auroc"},
        {"metric": "bogus"},
        {"metric": lambda y, p: np.nan},
        {"sample_ids": ["x"] * 40},
        {"sample_ids": [1]},
        {"metric": lambda y, p: p},
        {"greater_is_better": False},
    ],
)
def test_validation(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)


def test_bad_probabilities():
    with pytest.raises(ValueError, match="probabilities"):
        fp.audit(lambda x: predict(x) * 0.9, data, y, scores="probabilities")


def test_comparison_validation():
    for other in [
        run(sample_ids=reversed(range(40))),
        run(metric="f1"),
        run(scores="logits"),
    ]:
        with pytest.raises(ValueError):
            fp.compare(run(), other)


def test_saturated_auroc():
    scores = np.column_stack((np.zeros(len(y)), 1000 + y))
    assert (
        fp.audit(lambda _: scores, data, y, scores="logits", metric="auroc").baseline
        == 1
    )


def test_integer_mean_mask_keeps_fractions():
    report = fp.audit(
        lambda x: x["image"], data, y, task="regression", mask="mean", dropout=True
    )
    assert list(report.curves["image"].values()) == [0, 0.125, 0.25, 0.375, 0.5]


def test_tensor_dropout():
    torch = pytest.importorskip("torch")
    inputs = {k: torch.tensor(v).float() for k, v in data.items()}
    report = fp.audit(
        lambda x: torch.stack([1 - x["image"], x["image"]], 1),
        inputs,
        y,
        scores="logits",
        dropout=True,
    )
    assert report.curves["image"][1] == 0.5
    assert report.results["text"].confidence_shift == 0
    assert torch.equal(inputs["image"], torch.tensor(y))
