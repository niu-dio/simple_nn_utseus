"""An educational NumPy neural network package."""
from .data import load_mnist_from_csv
from .layers import Dense, Layer, ReLU, Sigmoid
from .losses import softmax, softmax_crossentropy_with_logits
from .training import forward, predict, train, train_network
from .utils import print_network_architecture, set_random_seed

__version__ = "0.1.0"
__all__ = [
    "Dense", "Layer", "ReLU", "Sigmoid", "forward", "load_mnist_from_csv",
    "predict", "print_network_architecture", "set_random_seed", "softmax",
    "softmax_crossentropy_with_logits", "train", "train_network",
]
