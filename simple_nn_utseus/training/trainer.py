"""Forward pass, backpropagation and mini-batch training."""
import numpy as np

from ..losses import softmax, softmax_crossentropy_with_logits

def forward(network, X):
    activations = []
    input = X

    for layer in network:
        input = layer.forward(input)
        activations.append(input)

    return activations


def predict(network, X):
    """Get predictions from the network"""
    # Get the output of the last layer
    logits = forward(network, X)[-1]
    # Return the class with highest score
    probs = softmax(logits)
    return np.argmax(probs, axis=-1)


def train(network, X, y):
    """Train the network on a batch of examples"""
    # Forward pass
    activations = forward(network, X)
    logits = activations[-1]

    # Compute loss and initial gradient
    loss, grad_logits = softmax_crossentropy_with_logits(logits, y)

    # Backward pass (backpropagation)
    grad_output = grad_logits
    for i in range(len(network))[::-1]:  # Reversed order
        layer = network[i]
        grad_output = layer.backward(grad_output)

    return loss


def train_network(network, X_train, y_train, X_val, y_val, num_epochs=50,
                  verbose=True, *, batch_size=256, seed=42):
    """Train in shuffled mini-batches and return per-epoch metrics."""
    if not network or num_epochs < 1 or batch_size < 1 or not len(X_train) or not len(X_val):
        raise ValueError("Expected a network, nonempty splits, and positive training settings.")
    rng = np.random.default_rng(seed)
    history = {"loss": [], "train_accuracy": [], "val_accuracy": []}
    for epoch in range(num_epochs):
        indices = rng.permutation(len(X_train))
        total_loss = 0.0
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            total_loss += train(network, X_train[batch], y_train[batch]) * len(batch)
        history["loss"].append(float(total_loss / len(indices)))
        history["train_accuracy"].append(float(np.mean(predict(network, X_train) == y_train)))
        history["val_accuracy"].append(float(np.mean(predict(network, X_val) == y_val)))
        if verbose:
            print(f"Epoch {epoch + 1}/{num_epochs}  loss={history['loss'][-1]:.4f}  "
                  f"train={history['train_accuracy'][-1]:.2%}  val={history['val_accuracy'][-1]:.2%}")
    return history
