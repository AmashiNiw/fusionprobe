# FusionProbe

FusionProbe measures how much a trained model relies on each input. It shuffles
one input at a time, reruns the model and measures the change in accuracy or
mean absolute error. It also tests what happens when an input is missing.

Install with `python -m pip install fusionprobe` on Python 3.10 or newer.

## Breast cancer subtype classification

A ridge classifier using mRNA and miRNA classified 66 of 70 held-out samples
correctly. Shuffling mRNA across all samples cost 49.24 percentage points.
Shuffling only within each subtype preserved the link between expression and
subtype, and accuracy rose by 3.60 points on average.

![Accuracy drop for global and within-subtype RNA shuffles](https://raw.githubusercontent.com/AmashiNiw/fusionprobe/main/tcga.png)

The model relied on mRNA. The global shuffle alone cannot tell us whether
it relied on pairing both assays from the same patient.
[Reproduce the TCGA analysis](https://github.com/AmashiNiw/fusionprobe#breast-cancer-subtype-classification).

## Smartphone activity recognition

Training without the gyroscope gave 89.68% accuracy. Replacing a missing
gyroscope with mean values at inference gave 82.15%.

![Activity accuracy for four gyroscope conditions](https://raw.githubusercontent.com/AmashiNiw/fusionprobe/main/activity.png)

[Reproduce the UCI HAR analysis](https://github.com/AmashiNiw/fusionprobe#smartphone-activity-recognition).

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
