"""Compare global and subtype-conditioned shuffles in the mixOmics TCGA subset."""
from hashlib import sha256
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

import fusionprobe as fp

REVISION = "54ada5c074a34a3466d2f30c54c54e43753170d3"
URL = f"https://raw.githubusercontent.com/mixOmics-org/mixOmics/{REVISION}/data/breast.TCGA.rda"
DIGEST = "0812db063ceee018470b59249a27289e8231909b9ec858c9b3e8fc9ead67af48"
ASSAYS = ("mRNA", "miRNA")
EXPORT = """
load("breast.rda")
train <- breast.TCGA$data.train
test <- breast.TCGA$data.test
for (key in c("mrna", "mirna")) {
    stopifnot(identical(colnames(train[[key]]), colnames(test[[key]])))
}
stopifnot(!length(intersect(rownames(train$mrna), rownames(test$mrna))))
export <- function(part, file) {
    ids <- rownames(part$mrna)
    labels <- match(as.character(part$subtype), c("Basal","Her2","LumA"))
    stopifnot(length(ids) == length(labels), !anyDuplicated(ids),
              identical(ids, rownames(part$mirna)), !anyNA(labels))
    write.table(cbind(labels-1, part$mrna, part$mirna), file,
                row.names=FALSE, col.names=FALSE)
}
export(train, "train.txt")
export(test, "test.txt")
"""


def dataset():
    cache = Path("breast.rda")
    if cache.exists():
        data = cache.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected TCGA archive checksum")
    if not cache.exists():
        cache.write_bytes(data)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "breast.rda").write_bytes(data)
        run(["Rscript", "--vanilla", "-e", EXPORT], cwd=root, check=True)
        return np.loadtxt(root / "train.txt"), np.loadtxt(root / "test.txt")


def experiment(train, test):
    if train.shape != (150, 385) or test.shape != (70, 385):
        raise ValueError("Unexpected cohort dimensions")
    features = train[:, 1:]
    scale = features.std(0)
    scale[scale == 0] = 1
    matrix = (features - features.mean(0)) / scale
    held_out = (test[:, 1:] - features.mean(0)) / scale
    targets = np.eye(3)[train[:, 0].astype(int)]
    prior = targets.mean(0)
    weights = matrix.T @ np.linalg.solve(matrix @ matrix.T + 150 * np.eye(150),
                                         targets - prior)
    inputs = {"mRNA": held_out[:, :200], "miRNA": held_out[:, 200:]}
    labels = test[:, 0].astype(int)

    def predict(batch):
        return np.column_stack([batch[key] for key in ASSAYS]) @ weights + prior

    def probe(groups):
        return fp.audit(predict, inputs, labels, strata=groups, repeats=100, seed=42)

    return probe(None), probe(labels)


def main():
    global_report, within = experiment(*dataset())
    for name, report in [("global", global_report), ("within", within)]:
        print(name, report.summary(), sep="\n")
        scope = "within subtype" if name == "within" else "all samples"
        report.to_html(f"tcga-{name}.html", note=f"TCGA breast subtype · shuffle: {scope} · "
                       "100 repeats · zero = training mean. Educational subset only.")
    chart(global_report, within)


def chart(global_report, within):
    from figures import figure_pair

    rows = []
    for assay in ASSAYS:
        for report, scope in [(global_report, "all samples"), (within, "same subtype")]:
            rows.append((f"{assay}, {scope}", 100 * report.results[assay].reliance,
                         assay == "mRNA"))
    figure_pair("tcga", "Accuracy loss after swapping RNA profiles",
                "TCGA breast cancer   /   70 samples   /   Percentage points, mean of 100 shuffles",
                rows, [-10, 0, 10, 20, 30, 40, 50], "Drop (pp)", 0)


if __name__ == "__main__":
    main()
