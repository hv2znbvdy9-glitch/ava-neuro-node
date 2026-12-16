import unittest
from dataclasses import replace

from ava import (
    DenseLayer,
    G15_DIMENSION,
    G15_MODULUS,
    HashChain,
    NeuralNetwork,
    evaluate_matrix_polynomial,
    validate_network,
)
from ava.hash_chain import verify_hash_chain
from ava.neural import forward


class MatrixPolynomialTests(unittest.TestCase):
    def test_constant_and_linear_terms(self):
        result = evaluate_matrix_polynomial((3, 2), ((1, 2), (0, 1)), modulus=17)
        self.assertEqual(result, ((5, 4), (0, 5)))

    def test_g15_profile_dimensions(self):
        identity = tuple(
            tuple(1 if row == column else 0 for column in range(G15_DIMENSION))
            for row in range(G15_DIMENSION)
        )
        result = evaluate_matrix_polynomial((4, 2), identity)
        self.assertEqual(len(result), G15_DIMENSION)
        self.assertEqual(result[0][0], 6 % G15_MODULUS)

    def test_rejects_non_square_ragged_and_invalid_inputs(self):
        for matrix in (((1, 2, 3), (4, 5, 6)), ((1, 2), (3,))):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                evaluate_matrix_polynomial((1,), matrix)
        with self.assertRaises(ValueError):
            evaluate_matrix_polynomial((True,), ((1,),))
        with self.assertRaises(ValueError):
            evaluate_matrix_polynomial((1,), ((1,),), modulus=1)


class HashChainTests(unittest.TestCase):
    def test_append_and_verify(self):
        chain = HashChain()
        chain.append({"event": "start", "value": 1})
        chain.append({"event": "finish"})
        self.assertTrue(chain.verify())
        self.assertTrue(verify_hash_chain(chain.entries))

    def test_rejects_mutated_payload_digest_link_and_non_json_value(self):
        chain = HashChain()
        first = chain.append({"value": 1})
        second = chain.append({"value": 2})
        self.assertFalse(verify_hash_chain((replace(first, payload={"value": 9}), second)))
        self.assertFalse(verify_hash_chain((first, replace(second, previous_hash="f" * 64))))
        self.assertFalse(verify_hash_chain((replace(first, index=True),)))
        with self.assertRaises(ValueError):
            chain.append({"not_finite": float("nan")})

    def test_append_copies_caller_payload(self):
        chain = HashChain()
        payload = {"nested": {"value": 1}}
        chain.append(payload)
        payload["nested"]["value"] = 2
        self.assertTrue(chain.verify())


class NeuralValidationTests(unittest.TestCase):
    def test_validates_and_runs_network(self):
        network = NeuralNetwork(
            (
                DenseLayer(((1.0, -1.0), (0.5, 0.5)), (0.0, 1.0), "relu"),
                DenseLayer(((2.0, 1.0),), (0.0,), "linear"),
            )
        )
        self.assertTrue(validate_network(network, input_size=2))
        self.assertEqual(forward(network, (2.0, 1.0)), (4.5,))

    def test_rejects_bad_dimensions_nonfinite_values_and_inputs(self):
        malformed = NeuralNetwork((DenseLayer(((1.0,),), (0.0,), "linear"),))
        with self.assertRaises(ValueError):
            validate_network(malformed, input_size=2)
        nonfinite = NeuralNetwork((DenseLayer(((float("inf"),),), (0.0,)),))
        with self.assertRaises(ValueError):
            validate_network(nonfinite, input_size=1)
        valid = NeuralNetwork((DenseLayer(((1.0,),), (0.0,)),))
        with self.assertRaises(ValueError):
            forward(valid, (float("nan"),))
        unsupported = NeuralNetwork((DenseLayer(((1.0,),), (0.0,), "sigmoid"),))
        with self.assertRaises(ValueError):
            validate_network(unsupported, input_size=1)
        malformed = NeuralNetwork((DenseLayer((1.0,), (0.0,)),))
        with self.assertRaises(ValueError):
            validate_network(malformed, input_size=1)
        boolean_weight = NeuralNetwork((DenseLayer(((True,),), (0.0,)),))
        with self.assertRaises(ValueError):
            validate_network(boolean_weight, input_size=1)


if __name__ == "__main__":
    unittest.main()
