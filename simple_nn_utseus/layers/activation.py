"""Activation layers."""
import numpy as np

from .base import Layer

class ReLU(Layer):
    def forward(self, input):
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output):
        relu_grad = self.input > 0
        return grad_output * relu_grad


class Sigmoid(Layer):
    """Elementwise sigmoid with overflow-safe exponentiation."""

    def forward(self, inputs):
        z = np.exp(-np.abs(inputs))
        self.output = np.where(inputs >= 0, 1 / (1 + z), z / (1 + z))
        return self.output

    def backward(self, grad_output):
        return grad_output * self.output * (1 - self.output)
