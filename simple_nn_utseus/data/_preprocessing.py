import numpy as np


def split_validation(images, labels, fraction, seed):
    if len(images) < 2 or not 0 < fraction < 1:
        raise ValueError("Expected at least two training rows and a validation fraction between zero and one.")
    count = max(1, int(len(images) * fraction))
    order = np.random.default_rng(seed).permutation(len(images))
    validation, training = order[:count], order[count:]
    return images[training], labels[training], images[validation], labels[validation]
