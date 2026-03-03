# FusionProbe

FusionProbe measures how much a trained model relies on each input. It shuffles
one input at a time, reruns the model and measures the change in accuracy or
mean absolute error. It also tests what happens when an input is missing.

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
