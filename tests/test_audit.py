import numpy as np
import pytest

import fusionprobe as fp

labels = np.arange(100) % 2
inputs = {"signal": labels, "noise": np.zeros_like(labels)}


def predict(batch):
    signal = batch["signal"]
    return np.stack([1 - signal, signal], axis=1)


def run(**options):
    return fp.audit(predict, inputs, labels, **options)


def test_known_signal():
    report = run()
    assert report == run()
    assert report.baseline == 1
    row = report.results["signal"]
    assert 0.4 < row.low <= row.reliance <= row.high < 0.6
    assert row.sensitivity == pytest.approx(row.reliance)
    assert row.masked_loss == 0.5
    assert report.results["noise"].reliance == 0
    report.assert_reliance("signal", 0.3)
    report.assert_robustness("noise", 0)
    with pytest.raises(AssertionError, match="signal"):
        report.assert_robustness("signal", 0.1)
    with pytest.raises(AssertionError, match="noise"):
        report.assert_reliance("noise", 0.1)


def test_stratified():
    assert run(strata=labels).results["signal"].reliance == 0


def test_regression():
    report = fp.audit(lambda batch: batch["signal"], inputs, labels,
                      task="regression", mask="mean")
    assert report.baseline == 0
    assert report.results["signal"].masked_loss == 0.5
    with pytest.raises(ValueError):
        fp.compare(report, run())


def test_joint_shuffle_preserves_alignment():
    data = {"first": labels, "second": labels}
    report = fp.audit(lambda batch: batch["first"] - batch["second"],
                      data, np.zeros(100), task="regression", pairwise=True)
    assert report.interactions["first", "second"] == pytest.approx(
        -2 * report.results["first"].reliance)


def test_harmful():
    result = fp.audit(predict, inputs, 1 - labels)
    assert result.results["signal"].reliance < -0.4


def test_outputs(tmp_path):
    report = run(mask=lambda value: value.copy())
    assert report.results["signal"].masked_loss == 0
    change = fp.compare(report, run(strata=labels))
    assert change.changes["signal"] < -0.4
    assert len(change.plot().axes[0].patches) == 4
    assert len(report.plot().axes[0].patches) == 2
    path = tmp_path / "audit.html"
    fp.audit(predict, {**inputs, "<script>": labels}, labels).to_html(path)
    assert "&lt;script&gt;" in path.read_text()


@pytest.mark.parametrize("options", [
    {"task": "retrieval"}, {"mask": "bad"}, {"repeats": 0}, {"bootstrap": 0},
    {"strata": labels[:1]}, {"strata": np.arange(100)}, {"mask": lambda value: value[:1]},
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        run(**options)


@pytest.mark.parametrize("output", [labels, np.zeros((100, 1)), np.full((100, 2), np.nan)])
def test_invalid_scores(output):
    with pytest.raises(ValueError):
        fp.audit(lambda batch: output, inputs, labels)


def test_tensors():
    torch = pytest.importorskip("torch")
    data = {name: torch.tensor(value).float() for name, value in inputs.items()}
    report = fp.audit(lambda batch: torch.stack([-batch["signal"], batch["signal"]], 1),
                      data, torch.tensor(labels))
    assert report == run()


def test_changing_class_count():
    def unstable(batch):
        scores = predict(batch)
        if batch["signal"] is labels:
            return scores
        return np.column_stack([scores, np.zeros(len(labels))])

    with pytest.raises(ValueError, match="classes changed"):
        fp.audit(unstable, inputs, labels)


@pytest.mark.parametrize("options", [{"strata": labels * np.nan}, {"repeats": 1.5}])
def test_invalid_sampling(options):
    with pytest.raises(ValueError):
        run(**options)
