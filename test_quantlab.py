from math import inf
import unittest
from quantlab import measure, quantize


class QuantizationTests(unittest.TestCase):
    def test_symmetric_grid(self):
        quantized = quantize([-1, 0, 1])
        self.assertEqual(quantized.codes.tolist(), [-127, 0, 127])
        self.assertEqual(quantized.dequantize(), [-1, 0, 1])

    def test_asymmetric_offset_and_error(self):
        weights = [-1, 0, 2, 5]
        quantized = quantize(weights, "asymmetric")
        self.assertNotEqual(quantized.zero_point, 0)
        self.assertEqual(quantized.dequantize()[1], 0)
        result = measure(weights, quantized)
        self.assertLessEqual(result["max_error"], quantized.scale / 2 + 1e-12)
        self.assertEqual(result["int8_weight_bytes"], 4)

    def test_zero_and_invalid(self):
        for mode in ("symmetric", "asymmetric"):
            self.assertEqual(quantize([0], mode).dequantize(), [0])
        for values in ([], [inf]):
            with self.assertRaises(ValueError):
                quantize(values)

    def test_subnormal_nonzero_weights(self):
        tiny = float.fromhex("0x0.0000000000001p-1022")
        for mode in ("symmetric", "asymmetric"):
            self.assertEqual(quantize([-tiny, 0, tiny], mode).dequantize(), [-tiny, 0, tiny])
