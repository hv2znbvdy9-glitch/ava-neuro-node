"""Small dependency-free dense-network validator and reference forward pass."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence
from typing import Literal

Activation = Literal["linear", "relu", "tanh"]


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True)
class DenseLayer:
    """Weights are stored as output-neuron rows, with one bias per row."""

    weights: tuple[tuple[float, ...], ...]
    biases: tuple[float, ...]
    activation: Activation = "linear"


@dataclass(frozen=True)
class NeuralNetwork:
    layers: tuple[DenseLayer, ...]


def validate_network(network: NeuralNetwork, input_size: int) -> bool:
    """Raise ValueError on malformed dimensions, unsupported activations, or NaN/Inf."""
    if (
        not isinstance(network, NeuralNetwork)
        or not isinstance(network.layers, Sequence)
        or isinstance(network.layers, (str, bytes))
        or not network.layers
    ):
        raise ValueError("network must contain at least one dense layer")
    if not isinstance(input_size, int) or isinstance(input_size, bool) or input_size < 1:
        raise ValueError("input_size must be a positive integer")

    expected_inputs = input_size
    for layer in network.layers:
        if (
            not isinstance(layer, DenseLayer)
            or not isinstance(layer.weights, Sequence)
            or isinstance(layer.weights, (str, bytes))
            or not layer.weights
            or not isinstance(layer.biases, Sequence)
            or isinstance(layer.biases, (str, bytes))
        ):
            raise ValueError("each layer must contain at least one neuron")
        if layer.activation not in ("linear", "relu", "tanh"):
            raise ValueError("unsupported activation")
        if len(layer.biases) != len(layer.weights):
            raise ValueError("each neuron must have exactly one bias")
        for weights, bias in zip(layer.weights, layer.biases):
            if not isinstance(weights, Sequence) or isinstance(weights, (str, bytes)):
                raise ValueError("neuron weights must be a sequence")
            if len(weights) != expected_inputs:
                raise ValueError("layer weight dimensions do not match previous output")
            if not all(_finite_number(value) for value in (*weights, bias)):
                raise ValueError("weights and biases must be finite numbers")
        expected_inputs = len(layer.weights)
    return True


def forward(network: NeuralNetwork, inputs: Sequence[float]) -> tuple[float, ...]:
    """Run a validated dense network using the declared activation per layer."""
    if not isinstance(inputs, Sequence) or isinstance(inputs, (str, bytes)) or not inputs:
        raise ValueError("inputs must be a non-empty sequence")
    validate_network(network, len(inputs))
    if not all(_finite_number(value) for value in inputs):
        raise ValueError("inputs must be finite numbers")

    values = inputs
    for layer in network.layers:
        output = []
        for weights, bias in zip(layer.weights, layer.biases):
            value = sum(weight * item for weight, item in zip(weights, values)) + bias
            if not math.isfinite(value):
                raise ValueError("network produced a non-finite value")
            if layer.activation == "relu":
                value = max(0.0, value)
            elif layer.activation == "tanh":
                value = math.tanh(value)
            output.append(value)
        values = tuple(output)
    return values
