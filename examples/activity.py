"""Reproduce the smartphone sensor audit on UCI HAR."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

import fusionprobe as fp

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DIGEST = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def archive_bytes():
    cache = Path("har.zip")
    data = cache.read_bytes() if cache.exists() else urlopen(URL, timeout=120).read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected HAR archive; verify the source and har.zip")
    if not cache.exists():
        cache.write_bytes(data)
    with ZipFile(BytesIO(data)) as outer:
        inner = outer.read("UCI HAR Dataset.zip")
    return inner


def dataset():
    with ZipFile(BytesIO(archive_bytes())) as archive:
        def read(name):
            return BytesIO(archive.read("UCI HAR Dataset/" + name + ".txt"))

        names = np.loadtxt(read("features"), dtype=str)[:, 1]

        def split(part):
            matrix = np.loadtxt(read(f"{part}/X_{part}"))
            labels = np.loadtxt(read(f"{part}/y_{part}"), dtype=int) - 1
            features = {
                sensor: matrix[:, [key in name and not name.startswith("angle")
                                   for name in names]]
                for sensor, key in [("Accelerometer", "Acc"), ("Gyroscope", "Gyro")]
            }
            return features, labels

        return split("train"), split("test")


def main():
    (train, labels), (test, truth) = dataset()

    def fit(sensors):
        def design(batch):
            return np.column_stack([np.ones(len(batch[sensors[0]])),
                                    *(batch[name] for name in sensors)])

        matrix = design(train)
        weights = np.linalg.solve(matrix.T @ matrix + np.eye(matrix.shape[1]),
                                  matrix.T @ np.eye(6)[labels])
        report = fp.audit(lambda batch: design(batch) @ weights, test, truth,
                          seed=42, mask="mean")
        print(report.summary())
        return report

    full = fit(list(train))
    reduced = fit(["Accelerometer"])
    comparison = fp.compare(full, reduced)
    from figures import figure_pair

    row = full.results["Gyroscope"]
    scores = [full.baseline, reduced.baseline, full.baseline - row.masked_loss,
              full.baseline - row.reliance]
    names = ["Both sensors", "Refit without gyroscope", "Replace with mean", "Shuffle gyroscope"]
    rows = [(name, 100 * score, index in (1, 2))
            for index, (name, score) in enumerate(zip(names, scores))]
    figure_pair("activity", "Training without a sensor vs. losing it at test time",
                "UCI HAR   /   2,947 windows   /   Six activities", rows,
                [70, 75, 80, 85, 90, 95, 100], "Accuracy", 70)
    comparison.plot().savefig("comparison.png", dpi=160)
    full.to_html("activity.html", note="UCI HAR · Six activities · Mean mask · 10 shuffles. "
                 "Windows overlap; row intervals do not measure uncertainty across people.")


if __name__ == "__main__":
    main()
