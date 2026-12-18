import numpy as np

from ..layers import Dense


def set_random_seed(seed=42):
    """Seed the random generator used by Dense initialization."""
    np.random.seed(seed)


def print_network_architecture(network):
    for index, layer in enumerate(network, 1):
        name = type(layer).__name__
        if isinstance(layer, Dense):
            inputs, outputs = layer.weights.shape
            name = f"{name} ({inputs} -> {outputs})"
        print(f"{index}. {name}")
