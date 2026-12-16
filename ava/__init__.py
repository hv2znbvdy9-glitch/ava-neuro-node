"""AVA reference components for matrix polynomials, hash chains, and model validation."""

from .hash_chain import HashChain, HashChainEntry, verify_hash_chain
from .matrix import G15_DIMENSION, G15_MODULUS, evaluate_matrix_polynomial
from .neural import DenseLayer, NeuralNetwork, validate_network

__all__ = [
    "DenseLayer",
    "G15_DIMENSION",
    "G15_MODULUS",
    "HashChain",
    "HashChainEntry",
    "NeuralNetwork",
    "evaluate_matrix_polynomial",
    "validate_network",
    "verify_hash_chain",
]
