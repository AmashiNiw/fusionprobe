# FusionProbe

Which inputs does your model use? What happens if one goes missing?

FusionProbe shuffles or masks one input at a time and measures the effect on
a trained model. Pass a prediction function and held-out data. The core package
needs only NumPy.

```python
import fusionprobe as fp

report = fp.audit(predict, {"image": images, "text": tokens}, labels,
                  scores="logits", dropout=True)
report.to_html("audit.html")
```

[Quickstart](https://github.com/AmashiNiw/fusionprobe#quickstart) · [PyTorch example](https://github.com/AmashiNiw/fusionprobe/blob/main/examples/sensors.py) · [Multi-omics](https://github.com/AmashiNiw/fusionprobe#breast-cancer-subtype-classification) · [Metrics and exports](https://github.com/AmashiNiw/fusionprobe#metrics-and-exports)

## Two models at 93% accuracy

We trained two neural networks to recognize six activities from a phone's
accelerometer and gyroscope. Both scored about 93% on people held out of
training. **When we zeroed the gyroscope signal, one scored 53% and the other 91%.**

![As gyroscope outages increase, accuracy falls to 53.34% with standard training and 90.57% with dropout. Losing the accelerometer reverses the advantage.](https://raw.githubusercontent.com/AmashiNiw/fusionprobe/main/sensors.png)

We gave the second model a 40% chance of seeing a zeroed gyroscope during
training. It retained most of its accuracy during that outage. Losing the accelerometer instead
cost it **78.69 percentage points**, up from 55.68 for the first model.

| Training | Both sensors | No gyroscope | No accelerometer |
| --- | ---: | ---: | ---: |
| Standard | 92.60% | 53.34% | 36.92% |
| Gyroscope dropout | 92.94% | 90.57% | 14.25% |

### Reproduce the comparison

From the repository root, run

```bash
python -m pip install ".[plot]" torch
python examples/sensors.py
```

Open **sensors.html** and select **Gyroscope → Mask penalty → Lowest first**
to find windows where the mask penalty fell most. A change of −2 means masking
turned a correct prediction into a mistake for the first model (+1) and fixed
a mistake for the second (−1). The script also writes individual reports,
JSON, summary CSVs and the figure above.


Data, training and evaluation

The [example](https://github.com/AmashiNiw/fusionprobe/blob/main/examples/sensors.py) downloads and checks the SHA-256 digest of
[UCI HAR](https://doi.org/10.24432/C54S4K) (Reyes-Ortiz et al., CC BY 4.0).
It uses the official participant split of 7,352 training and 2,947 test windows.

- Each branch processes 128 time steps on three axes, using total acceleration
  or gyroscope readings. Standardize each channel with training statistics.
- Fit two 1D convolutional networks with identical initialization, minibatches
  and linear fusion heads. Train for 10 epochs with AdamW and seed 42.
  Only the probability of dropping the gyroscope changes.
- Zero the standardized signal in a random subset of test windows. Repeat
  10 times per fraction. Cache each encoder's output for intact and zeroed
  windows. Check intact predictions against the full network.
- The windows overlap. Row intervals cannot measure uncertainty across people.
  These are two runs on one split with PyTorch 2.10.0 on CPU. Hardware and
  library versions can affect the results.



## Quickstart

Install with `python -m pip install fusionprobe` on Python 3.10 or newer.


This classifier always follows the image. Matching text changes its confidence
from 51% to 99% without changing the winning class.

```python
import numpy as np
import fusionprobe as fp

labels = np.arange(100) % 2
inputs = {"image": labels.copy(), "text": labels.copy()}

def predict(batch):
    image = batch["image"]
    confidence = np.where(image == batch["text"], 0.99, 0.51)
    p = np.where(image == 1, confidence, 1 - confidence)
    return np.column_stack([1 - p, p])

report = fp.audit(predict, inputs, labels, scores="probabilities", seed=42)
print(report.summary())
report.assert_reliance("image", min_drop=0.20)
report.to_html("audit.html")
```

Shuffling text leaves accuracy unchanged. The **confidence shift** column
shows how much the probability of the original winning class moved on average,
in either direction.

## Metrics and exports

```python
options = dict(scores="logits", metric="balanced_accuracy", dropout=True,
               sample_ids=window_ids, seed=42)
before = fp.audit(first_model, inputs, labels, **options)
after = fp.audit(second_model, inputs, labels, **options)
comparison = fp.compare(before, after)
comparison.to_html("comparison.html")
comparison.to_json("comparison.json")
comparison.to_csv("summary.csv")
comparison.to_csv("windows.csv", table="samples")
comparison.to_csv("dropout.csv", table="curves")
```

- Choose `metric="f1"` for macro F1, `"balanced_accuracy"` for mean class
  recall, or `"auroc"` for binary AUROC with class 1 positive. For AUROC
  or confidence shifts specify `scores="logits"` or `"probabilities"`.
- A callable `metric(y_true, raw_output)` receives NumPy arrays and returns
  one finite number. Use `greater_is_better=False` for a loss. Callables
  default to maximizing for classification and minimizing for regression.
- `dropout=True` masks roughly 0%, 25%, 50%, 75% and 100% of the rows for
  one input at a time. Each repeat uses nested random subsets shared across
  inputs. `report.curves` stores penalties. The HTML plots the resulting score.
- `report.per_sample["text"][i]` gives row *i*'s mean error change, sensitivity,
  mask error change and optional confidence shift. Row errors always use
  classification mistakes or absolute errors, even when scoring by AUROC.
- HTML runs offline. JSON includes all tables. CSV also supports
  `table="interactions"` after a pairwise audit. HTML, JSON and sample CSVs
  include row IDs. Use anonymous IDs or keep the default row numbers.

## Breast cancer subtype classification

A ridge classifier trained on mRNA and miRNA profiles classified 66 of 70
held-out samples correctly. How much of that accuracy depended on matching
both assays to the same person?

![Accuracy drop for global and within-subtype RNA shuffles](https://raw.githubusercontent.com/AmashiNiw/fusionprobe/main/tcga.png)

Shuffling mRNA across the test set cost 49.24 percentage points. That shuffle
breaks the pairing between assays and the link between mRNA and subtype.
To separate them, we repeated the audit with
`strata=labels`. Each sample then received an mRNA profile from its own subtype.

Accuracy rose 3.60 points on average in the second audit, even though 6.74%
of predictions changed. The large drop in the first audit is evidence of
reliance on mRNA. On its own it tells us little about patient-specific pairing.

Install `fusionprobe[plot]` and run `python examples/tcga.py` with base R on PATH to decode the data.
The script downloads and verifies the source file, caches it as `breast.rda`
and writes two HTML reports. The labels restrict swaps only in the second
audit. The classifier never sees them at inference.


Source, alignment, model and interpretation

The [script](https://github.com/AmashiNiw/fusionprobe/blob/main/examples/tcga.py) downloads the [mixOmics breast.TCGA subset](https://github.com/mixOmics-org/mixOmics/blob/54ada5c074a34a3466d2f30c54c54e43753170d3/man/breast.TCGA.Rd)
from a pinned revision and verifies SHA-256. Data from [TCGA](https://www.cancer.gov/tcga).
See [Singh et al., DIABLO](https://doi.org/10.1093/bioinformatics/bty1054).

- Keep the provided 150/70 split. Verify assay row IDs, non-overlapping split IDs
  and feature order. Use subtype labels in supplied order. Protein is train-only.
- Standardize 200 mRNA and 184 miRNA features using training statistics.
  Fit one-hot ridge regression (penalty 150, unpenalized intercept), then argmax.
- Shuffle one assay at a time for 100 repeats. The second audit uses true test
  labels (21 Basal, 14 Her2, 35 LumA) **only** to restrict swaps, not for prediction.
  It is a retrospective diagnostic.
- This is a small, prefiltered teaching dataset. Subtypes are expression-related.
  Neither score establishes clinical utility, causal effects or biological synergy.
  Repeated permutations do not create additional independent patients.



## Smartphone activity recognition

![Activity accuracy for four gyroscope conditions](https://raw.githubusercontent.com/AmashiNiw/fusionprobe/main/activity.png)

A classifier trained without gyroscope features scored 89.68%. Feeding mean
values to the original two-sensor classifier instead gave 82.15%. If you plan
to use mean imputation when a sensor fails, test that fallback directly.

Install `fusionprobe[plot]` and run `python examples/activity.py` to download the
[UCI HAR dataset](https://doi.org/10.24432/C54S4K) (61 MB) and reproduce
the figure. Both ridge classifiers use the supplied participant split. The
2,947 test windows overlap, so the row bootstrap doesn't measure uncertainty
across participants. The mask uses test means for illustration.

## Using your own model

Pass a function that accepts a dictionary of aligned NumPy arrays or PyTorch
tensors and returns one row per sample. Use held-out data and deterministic
inference. For PyTorch, call `model.eval()` and run the audit under
`torch.inference_mode()`. The function receives the full dataset. Batch inside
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

For default accuracy and MAE only, the 95% intervals resample per-row
penalties with the shuffles held fixed
(500 bootstrap draws). They assume independent rows. Assertions use point
estimates. Compare checkpoints on identical rows with the same settings.
FusionProbe checks ordered IDs, sample count, task, modality names, metric
name, direction and score format. With default IDs it cannot detect reordered
data. Check that custom functions with the same name are equivalent.

## Development

Run `python -m pip install ".[test]"` and `python -m pytest`. Install PyTorch
to include the tensor integration test. No dataset is needed for tests.

## License

FusionProbe is [MIT licensed](https://github.com/AmashiNiw/fusionprobe/blob/main/LICENSE). The example datasets retain their original terms.
