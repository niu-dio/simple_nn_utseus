# simple_nn_utseus

UTSEUS Session 6 · Python Packaging · Niu Shukang

A NumPy neural network for MNIST digit classification. The course script is organized into data loading, layers, losses, training, and utility subpackages. The model uses fully connected layers with ReLU activations and learns with mini-batch gradient descent.

## Install and test

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
python examples/verify_installation.py
python examples/import-examples.py
```

The build creates a wheel and source distribution under `dist/`. GitHub Actions also builds both and checks the wheel in a clean environment.

## Train on MNIST

Obtain the label-first MNIST CSVs from the course directory, or convert the [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) to CSV. Use the digit label as the first column and the 784 pixel values as the remaining columns.

```bash
python examples/train_mnist_example.py --train-csv mnist_train.csv --test-csv mnist_test.csv --epochs 10
```

The example normalizes pixels, reserves 10% of the training data for validation, trains a 784 → 128 → 64 → 10 network, and reports accuracy on the separate test set.

```python
from simple_nn_utseus import Dense, ReLU, load_mnist_from_csv, predict, train_network

x_train, y_train, x_val, y_val, x_test, y_test = load_mnist_from_csv(
    "mnist_train.csv", "mnist_test.csv"
)
network = [Dense(784, 64), ReLU(), Dense(64, 10)]
train_network(network, x_train, y_train, x_val, y_val, num_epochs=5)
predictions = predict(network, x_test)
```

## Verification

Six tests passed, and the wheel installed and imported successfully in a clean virtual environment. With CSVs converted from the Keras MNIST archive, 10 epochs achieved 96.43% validation accuracy and 96.84% test accuracy (10,000 test images).

## Course references

[Session 6 assignment](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-6/practice-1-python-packaging.md) · [Session 5 source](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-5/code-my_nn/code-my_nn.py)
