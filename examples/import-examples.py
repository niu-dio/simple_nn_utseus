"""Demonstrate the package's supported import paths."""

from simple_nn_utseus import Dense, ReLU, load_mnist_from_csv
from simple_nn_utseus import layers
from simple_nn_utseus.data import load_mnist_from_csv as subpackage_loader
from simple_nn_utseus.layers.activation import ReLU as module_relu
from simple_nn_utseus.layers.dense import Dense as module_dense


if __name__ == "__main__":
    assert Dense is layers.Dense is module_dense
    assert ReLU is layers.ReLU is module_relu
    assert load_mnist_from_csv is subpackage_loader
    print("Top-level, subpackage, and module imports all work.")
