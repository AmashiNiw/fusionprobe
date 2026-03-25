"""Scoring conventions for held-out predictions."""

import numpy as np


def probabilities(output, scores):
    if scores == "probabilities":
        if (
            (output < 0).any()
            or (output > 1).any()
            or not np.allclose(output.sum(1), 1)
        ):
            raise ValueError("Expected probabilities with unit row sums")
        return output
    weights = np.exp(output - output.max(1, keepdims=True))
    return weights / weights.sum(1, keepdims=True)


def classification_score(truth, output, metric, scores):
    if metric == "auroc":
        if output.shape[1] != 2 or np.unique(truth).size != 2:
            raise ValueError("AUROC requires two classes present")
        # Logit margins preserve rank even when softmax rounds to 1.
        positive = output[:, 1] - output[:, 0] if scores == "logits" else output[:, 1]
        # Count positive-negative pairs in the correct order, splitting ties.
        negatives = np.sort(positive[truth == 0])
        positives = positive[truth == 1]
        left = negatives.searchsorted(positives)
        right = negatives.searchsorted(positives, side="right")
        return (left + right).mean() / (2 * len(negatives))
    prediction = output.argmax(1)
    labels = np.union1d(truth, prediction)
    hits = np.bincount(prediction[prediction == truth], minlength=output.shape[1])
    actual = np.bincount(truth.astype(int), minlength=output.shape[1])
    if metric == "balanced_accuracy":
        present = actual > 0
        return np.mean(hits[present] / actual[present])
    total = actual + np.bincount(prediction, minlength=output.shape[1])
    labels = labels.astype(int)
    return np.mean(2 * hits[labels] / total[labels])
