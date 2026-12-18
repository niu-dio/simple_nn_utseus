"""Stable softmax and mean cross-entropy."""
import numpy as np


def _log_softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax(logits):
    return np.exp(_log_softmax(logits))


def softmax_crossentropy_with_logits(logits, labels):
    log_probs = _log_softmax(logits)
    rows = np.arange(len(labels))
    loss = -log_probs[rows, labels].mean()
    gradient = np.exp(log_probs)
    gradient[rows, labels] -= 1
    return loss, gradient / len(labels)
