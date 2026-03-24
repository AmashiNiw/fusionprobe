# FusionProbe

Measure how much a trained model relies on each input. FusionProbe shuffles or
masks one input at a time and records which predictions change.

```python
import fusionprobe as fp

report = fp.audit(predict, {"mRNA": mrna, "miRNA": mirna}, labels)
print(report.summary())
```

[Runnable example](#example) · [Breast cancer](#breast-cancer-subtype-classification) · [Activity recognition](#smartphone-activity-recognition)

Install with `python -m pip install fusionprobe` on Python 3.10 or newer.
The core package requires only NumPy. For the figures below, install
`python -m pip install "fusionprobe[plot]"` and run the example scripts from the repository root.

## Breast cancer subtype classification

A ridge classifier trained on mRNA and miRNA profiles classified 66 of 70
held-out samples correctly. How much of that accuracy depended on matching
both assays to the same person?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="tcga-dark.png">
  <img src="tcga.png" alt="Accuracy drop for global and within-subtype RNA shuffles">
</picture>

Shuffling mRNA across the test set cost 49.24 percentage points. That shuffle
breaks two relationships: the match between the assays and the link between
mRNA and the subtype. To separate them, we repeated the audit with
`strata=labels`. Each sample then received an mRNA profile from its own subtype.

Accuracy rose 3.60 points on average in the second audit, even though 6.74%
of predictions changed. The large drop in the first audit is evidence of
reliance on mRNA. On its own it tells us little about patient-specific pairing.

Run `python examples/tcga.py` with base R on PATH to decode the data.
The script downloads and verifies the source file, caches it as `breast.rda`
and writes two HTML reports. The labels restrict swaps only in the second
audit; they aren't inputs to the classifier.

<details>
<summary>Source, alignment, model and interpretation</summary>

The [script](examples/tcga.py) downloads the [mixOmics breast.TCGA subset](https://github.com/mixOmics-org/mixOmics/blob/54ada5c074a34a3466d2f30c54c54e43753170d3/man/breast.TCGA.Rd)
from a pinned revision and verifies SHA-256. Data from [TCGA](https://www.cancer.gov/tcga);
see [Singh et al., DIABLO](https://doi.org/10.1093/bioinformatics/bty1054).

- Keep the provided 150/70 split. Verify assay row IDs, non-overlapping split IDs
  and feature order; use subtype labels in supplied order. Protein is train-only.
- Standardize 200 mRNA and 184 miRNA features using training statistics.
  Fit one-hot ridge regression (penalty 150, unpenalized intercept), then argmax.
- Shuffle one assay at a time for 100 repeats. The second audit uses true test
  labels (21 Basal, 14 Her2, 35 LumA) **only** to restrict swaps, not for prediction.
  It is a retrospective diagnostic, not a deployment procedure.
- This is a small, prefiltered teaching dataset. Subtypes are expression-related;
  neither score establishes clinical utility, causal effects or biological synergy.
  Repeated permutations do not create additional independent patients.

</details>

## Smartphone activity recognition

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="activity-dark.png">
  <img src="activity.png" alt="Activity accuracy for four gyroscope conditions">
</picture>

A classifier trained without gyroscope features scored 89.68%. Feeding mean
values to the original two-sensor classifier instead gave 82.15%. If you plan
to use mean imputation when a sensor fails, test that fallback directly.

Run `python examples/activity.py` to download the
[UCI HAR dataset](https://doi.org/10.24432/C54S4K) (61 MB) and reproduce
the figure. Both ridge classifiers use the supplied participant split. The
2,947 test windows overlap, so the row bootstrap doesn't measure uncertainty
across participants. The mask uses test means for illustration.

## Example


This classifier accepts two inputs but reads only the first. A reliance check
can catch the same problem after a model update.

```python
import numpy as np
import fusionprobe as fp

labels = np.arange(100) % 2
inputs = {"image": labels.copy(), "text": labels.copy()}

def predict(batch):
    image = batch["image"]
    return np.column_stack([1 - image, image])

report = fp.audit(predict, inputs, labels, seed=42)
print(report.summary())
report.assert_reliance("image", min_drop=0.20)
```

The classifier is 100% accurate. Shuffling images costs about 50 percentage
points. Shuffling text changes no predictions. If the model is supposed to use
text, `report.assert_reliance("text", min_drop=0.05)` would fail here.

## Using your own model

Pass a function that accepts a dictionary of aligned NumPy arrays or PyTorch
tensors and returns one row per sample. Use held-out data and deterministic
inference. For PyTorch, call `model.eval()` and run the audit under
`torch.inference_mode()`. The function receives the full dataset; batch inside
it if necessary.

- Classification: return an N × C array of scores and supply integer labels
  from 0 to C−1. For binary probabilities use two columns, 1−p and p.
- Regression: set `task="regression"` and use length-N vectors for predictions
  and targets.
- `report.to_html("audit.html")` writes a standalone report.
  Install the `plot` extra for `report.plot()` and `fp.compare(old, new).plot()`.

## Reading the results

**Reliance** is the mean accuracy drop or MAE increase over 10 shuffles by
default. An accuracy drop of 0.05 means five percentage points. **Sensitivity**
is the fraction of labels that change, or the mean absolute prediction change
for regression. A prediction can change without affecting overall accuracy.

**Mask penalty** measures the same loss change after replacing an input with
zeros. Use `mask="mean"` or a shape-preserving function for a different fallback.
Choose a replacement your model can handle. Masking and shuffling can both
create unrealistic examples.

Use `strata=groups` to shuffle only within groups. With `pairwise=True`, the
report also gives the joint penalty minus both individual penalties, using the
same permutation for both inputs. This doesn't establish biological synergy.

The 95% intervals resample per-row penalties with the shuffles held fixed
(500 bootstrap draws). They assume independent rows. Assertions use point
estimates. Compare checkpoints on identical rows with the same settings;
FusionProbe checks sample count, task and modality names, not sample IDs.

## Development

Run `python -m pip install ".[test]"` and `python -m pytest`. Install PyTorch
to include the tensor integration test. Neither dataset is needed for tests.

## License

FusionProbe is [MIT licensed](LICENSE). The example datasets retain their original terms.
