import numpy as np
import pytest

from simple_nn_utseus import (
    Dense, ReLU, Sigmoid, load_mnist_from_csv, predict, set_random_seed,
    softmax, softmax_crossentropy_with_logits, train_network,
)


def test_dense_backward_uses_preupdate_weights():
    layer = Dense(2, 1, learning_rate=0.1)
    layer.weights[:] = [[2], [3]]
    np.testing.assert_allclose(layer.forward(np.array([[4, 5]])), [[23]])
    np.testing.assert_allclose(layer.backward(np.array([[1]])), [[2, 3]])
    np.testing.assert_allclose(layer.weights, [[1.6], [2.5]])
    np.testing.assert_allclose(layer.biases, [-0.1])


@pytest.mark.parametrize("layer,values,grad", [
    (ReLU(), [0, 0, 2], [0, 0, 1]),
    (Sigmoid(), [0.119202922, 0.5, 0.880797078], [0.104993585, 0.25, 0.104993585]),
])
def test_activations(layer, values, grad):
    np.testing.assert_allclose(layer.forward(np.array([-2, 0, 2])), values)
    np.testing.assert_allclose(layer.backward(np.ones(3)), grad)


def test_crossentropy_with_extreme_logits():
    logits = np.array([[1000, -1000], [0, 0]])
    loss, gradient = softmax_crossentropy_with_logits(logits, np.array([1, 0]))
    assert loss == pytest.approx((2000 + np.log(2)) / 2)
    np.testing.assert_allclose(softmax(logits).sum(1), 1)
    np.testing.assert_allclose(gradient.sum(1), 0)


def test_training_learns_separating_boundary():
    set_random_seed()
    x = np.array([[-3], [-2], [-1], [1], [2], [3]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    network = [Dense(1, 8), ReLU(), Dense(8, 2)]
    history = train_network(network, x, y, x, y, num_epochs=30, verbose=False, batch_size=2)
    assert history["loss"][-1] < history["loss"][0]
    np.testing.assert_array_equal(predict(network, x), y)


def test_mnist_loader_normalizes_and_keeps_test_rows(tmp_path):
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    rows = np.zeros((4, 785), dtype=int)
    rows[:, 0] = np.arange(4)
    rows[:, 1] = 255
    np.savetxt(train, rows, delimiter=",", fmt="%d",
               header="label," + ",".join(f"pixel{i}" for i in range(784)), comments="")
    np.savetxt(test, rows[:2], delimiter=",", fmt="%d")
    xt, yt, xv, yv, xe, ye = load_mnist_from_csv(train, test, val_split=0.25)
    assert (xt.shape, xv.shape, xe.shape) == ((3, 784), (1, 784), (2, 784))
    assert set(yt).isdisjoint(yv)
    np.testing.assert_array_equal(ye, [0, 1])
    np.testing.assert_array_equal(xe[:, 0], [1, 1])
