"""Train the course MLP and evaluate on the held-out MNIST test set."""
import argparse

import numpy as np

from simple_nn_utseus import (
    Dense, ReLU, load_mnist_from_csv, predict, print_network_architecture,
    set_random_seed, train_network,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", default="mnist_train.csv")
    parser.add_argument("--test-csv", default="mnist_test.csv")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    set_random_seed()
    x_train, y_train, x_val, y_val, x_test, y_test = load_mnist_from_csv(
        args.train_csv, args.test_csv
    )
    print(f"Training: {len(y_train)}, validation: {len(y_val)}, test: {len(y_test)}")
    model = [Dense(784, 128), ReLU(), Dense(128, 64), ReLU(), Dense(64, 10)]
    print_network_architecture(model)
    train_network(model, x_train, y_train, x_val, y_val, args.epochs,
                  batch_size=args.batch_size)
    print(f"Test accuracy: {np.mean(predict(model, x_test) == y_test):.2%}")


if __name__ == "__main__":
    main()
