from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Result:
    reliance: float
    low: float | None
    high: float | None
    sensitivity: float
    masked_loss: float
    confidence_shift: float | None = None


@dataclass(frozen=True)
class Sample:
    error_change: float
    sensitivity: float
    masked_error_change: float
    confidence_shift: float | None


class Exports:
    def to_html(self, path, *, note=""):
        """Save an interactive, standalone report."""
        from .html import render

        Path(path).write_text(render(self, note), encoding="utf-8")

    def to_json(self, path):
        import json

        from .export import payload

        Path(path).write_text(
            json.dumps(payload(self), allow_nan=False, ensure_ascii=False),
            encoding="utf-8",
        )

    def to_csv(self, path, *, table="summary"):
        from .export import csv_table

        csv_table(self, path, table)


@dataclass
class Report(Exports):
    task: str
    samples: int
    baseline: float
    results: dict[str, Result]
    interactions: dict[tuple[str, str], float]

    metric: str | None = None
    greater_is_better: bool = True
    sample_ids: tuple[str, ...] = ()
    per_sample: dict[str, tuple[Sample, ...]] = field(default_factory=dict)
    curves: dict[str, dict[float, float]] = field(default_factory=dict)
    scores: str | None = None

    @property
    def metric_name(self):
        return self.metric or ("Accuracy" if self.task == "classification" else "MAE")

    def assert_reliance(self, name, min_drop):
        """Fail if the estimated permutation penalty falls below a threshold."""
        value = self.results[name].reliance
        if not isfinite(value) or not value >= min_drop:
            raise AssertionError(
                f"{name}: reliance {value:.4g}, expected >= {min_drop}"
            )

    def assert_robustness(self, name, max_drop):
        """Fail if the masking penalty exceeds a threshold."""
        value = self.results[name].masked_loss
        if not isfinite(value) or not value <= max_drop:
            raise AssertionError(
                f"{name}: masking penalty {value:.4g}, expected <= {max_drop}"
            )

    def summary(self):
        metric = self.metric_name
        title = f"{metric}: {self.baseline:.4f}   |   {self.samples} samples"
        lines = [
            title,
            "",
            "Modality          Reliance     95% CI           Sensitivity    Mask penalty    Confidence shift",
        ]
        for name, row in sorted(
            self.results.items(), key=lambda item: -item[1].reliance
        ):
            interval = (
                f"[{row.low:+.4f}, {row.high:+.4f}]" if row.low is not None else "—"
            )
            shift = (
                "—" if row.confidence_shift is None else f"{row.confidence_shift:.4f}"
            )
            lines.append(
                f"{name:16} {row.reliance:+9.4f}   {interval:19}"
                f"   {row.sensitivity:10.4f}   {row.masked_loss:+10.4f}    {shift}"
            )
        for (first, second), effect in self.interactions.items():
            lines.append(f"{first} + {second}: excess joint penalty {effect:+.4f}")
        return "\n".join(lines)

    def plot(self):
        return _plot(self)


def _plot(before, after=None):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(
        figsize=(8, max(3, len(before.results) * 0.8)), layout="constrained"
    )
    axis.spines[:].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e1ebef")
    names = list(before.results)
    for index, report in enumerate([before, after] if after else [before]):
        offset = (index - 0.5) * 0.38 if after else 0
        bars = axis.barh(
            [pos + offset for pos in range(len(names))],
            [report.results[name].reliance for name in names],
            height=0.36 if after else 0.65,
            color=["#494652", "#c54a21"][index],
            label=["Before", "After"][index],
        )
        axis.bar_label(bars, fmt="%.3g", padding=4)
    axis.margins(x=0.2)
    axis.set_yticks(range(len(names)), names)
    axis.axvline(0, color="#344354", linewidth=1)
    axis.set_xlabel(
        before.metric_name + (" drop" if before.greater_is_better else " increase")
    )
    axis.set_title("Reliance by input")
    if after:
        axis.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return figure


@dataclass
class Comparison(Exports):
    before: Report
    after: Report

    @property
    def changes(self):
        return {
            name: self.after.results[name].reliance - row.reliance
            for name, row in self.before.results.items()
        }

    def plot(self):
        return _plot(self.before, self.after)


def compare(before, after):
    """Compare audits run on the same held-out examples."""
    if (
        before.task != after.task
        or before.samples != after.samples
        or before.sample_ids != after.sample_ids
        or before.metric != after.metric
        or before.greater_is_better != after.greater_is_better
        or before.scores != after.scores
        or before.results.keys() != after.results.keys()
    ):
        raise ValueError("Incompatible audits")
    return Comparison(before, after)
