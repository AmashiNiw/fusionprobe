"""Train two sensor CNNs on the official UCI HAR participant split."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch
from activity import archive_bytes
from torch import nn

import fusionprobe as fp


def dataset():
    with ZipFile(BytesIO(archive_bytes())) as archive:

        def read(part, key):
            path = f"UCI HAR Dataset/{part}/{key}_{part}.txt"
            return np.loadtxt(BytesIO(archive.read(path)), dtype=np.float32)

        def split(part):
            inputs = {}
            for name, key in [
                ("Accelerometer", "total_acc"),
                ("Gyroscope", "body_gyro"),
            ]:
                axes = [read(part, f"Inertial Signals/{key}_{axis}") for axis in "xyz"]
                inputs[name] = torch.from_numpy(np.stack(axes, axis=1))
            return inputs, torch.from_numpy(read(part, "y")).long() - 1

        train, labels = split("train")
        test, truth = split("test")
        for key, x in train.items():
            sd, mean = torch.std_mean(x, (0, 2), keepdim=True)
            train[key] = (x - mean) / sd
            test[key] = (test[key] - mean) / sd
        return train, labels, test, truth


def encoder():
    return nn.Sequential(
        nn.Conv1d(3, 24, 7, stride=2, padding=3),
        nn.BatchNorm1d(24),
        nn.ReLU(),
        nn.Conv1d(24, 48, 5, stride=2, padding=2),
        nn.BatchNorm1d(48),
        nn.ReLU(),
        nn.Conv1d(48, 64, 3, padding=1),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
    )


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.acc = encoder()
        self.gyro = encoder()
        self.head = nn.Linear(128, 6)

    def forward(self, acc, gyro):
        return self.head(torch.cat([self.acc(acc), self.gyro(gyro)], dim=1))


def fit(train, labels, rate):
    torch.manual_seed(42)
    model = Classifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(10):
        for idx in torch.randperm(len(labels)).split(128):
            keep = torch.rand(len(idx), 1, 1) >= rate
            logits = model(train["Accelerometer"][idx], train["Gyroscope"][idx] * keep)
            loss = nn.functional.cross_entropy(logits, labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def measure(model, test, truth):
    # Each audit perturbation selects an intact window or its zero replacement.
    # Cache both encoder outputs so only the fusion layer needs repeated evaluation.
    features = {}
    for name, branch in zip(test, [model.acc, model.gyro]):
        x = test[name]
        features[name] = torch.cat(
            [
                branch(torch.zeros_like(x[:1])),
                *(branch(chunk) for chunk in x.split(256)),
            ]
        )

    def predict(batch):
        return model.head(torch.cat([features[k][batch[k]] for k in features], dim=1))

    indices = {k: torch.arange(1, len(truth) + 1) for k in test}
    torch.testing.assert_close(
        predict(indices),
        torch.cat(
            [model(a, g) for a, g in zip(*(x.split(256) for x in test.values()))]
        ),
    )
    return fp.audit(
        predict,
        indices,
        truth,
        scores="logits",
        dropout=True,
        seed=42,
        sample_ids=[f"W{i:04}" for i in range(1, len(truth) + 1)],
    )


def main():
    torch.set_num_threads(2)
    train, labels, test, truth = dataset()
    reports = []
    for rate, name in [(0.0, "standard"), (0.4, "dropout")]:
        report = measure(fit(train, labels, rate), test, truth)
        print(report.summary())
        report.to_html(
            f"{name}.html",
            note=f"UCI HAR · Gyroscope omitted in {rate:.0%} of training windows on average. Windows overlap, so row intervals do not measure uncertainty across people.",
        )
        report.to_json(f"{name}.json")
        report.to_csv(f"{name}.csv")
        reports.append(report)
    comparison = fp.compare(*reports)
    comparison.to_html(
        "sensors.html",
        note="UCI HAR · Before = standard training. After = 40% gyroscope dropout during training. Windows overlap, so row intervals do not measure uncertainty across people.",
    )
    comparison.to_json("sensors.json")
    comparison.to_csv("sensors.csv")

    chart()


def chart():
    import json
    from pathlib import Path

    from matplotlib import pyplot as plt

    results = json.loads(Path("sensors.json").read_text(encoding="utf-8"))
    for dark in (False, True):
        paper, ink, muted, line, accent = (
            ("#161619", "#faf8f2", "#c1bec2", "#424147", "#ff936e")
            if dark
            else ("#fcfbf8", "#242329", "#605f64", "#dedcd6", "#b63a14")
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.25), facecolor=paper)
        fig.subplots_adjust(left=0.077, right=0.91, bottom=0.19, top=0.66, wspace=0.5)
        fig.text(
            0.035,
            0.88,
            "What happens when a sensor goes missing?",
            family="DejaVu Serif",
            fontsize=21,
            color=ink,
        )
        fig.text(
            0.035,
            0.8,
            "UCI HAR    /    2,947 test windows    /    Accuracy",
            fontsize=11,
            color=muted,
        )
        for ax, name in zip(axes, ["Gyroscope", "Accelerometer"]):
            ax.set_title(name + " missing", loc="left", fontsize=13, color=ink, pad=10)
            ax.set(xlim=(-0.025, 1.02), ylim=(0, 100), facecolor=paper)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=7, labelcolor=muted, labelsize=10)
            ax.set_xticks(np.linspace(0, 1, 5), ["0%", "25%", "50%", "75%", "100%"])
            ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
            ax.grid(axis="y", color=line)
            for run, color, label, marker in [
                ("before", ink, "Standard training", "o"),
                ("after", accent, "Gyroscope dropout", "s"),
            ]:
                report = results[run]
                curve = report["curves"][name]
                accuracy = [100 * (report["baseline"] - v) for v in curve.values()]
                ax.plot(
                    list(map(float, curve)),
                    accuracy,
                    marker=marker,
                    color=color,
                    label=label,
                    lw=2,
                    ms=6,
                )
                ax.text(
                    1.055,
                    accuracy[-1],
                    f"{accuracy[-1]:.2f}%",
                    va="center",
                    color=color,
                    fontsize=11,
                    weight="bold",
                )
        axes[0].legend(
            bbox_to_anchor=(1.22, 1.43),
            loc="upper left",
            ncol=2,
            frameon=False,
            labelcolor="linecolor",
            fontsize=10.5,
            columnspacing=1.2,
        )
        fig.text(
            0.5,
            0.05,
            "Share of windows with that sensor zeroed",
            ha="center",
            fontsize=11,
            color=muted,
        )
        fig.savefig("sensors-dark.png" if dark else "sensors.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
