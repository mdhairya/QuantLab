import unittest

from linear import Linear
from quantlab import quantize


class LinearTests(unittest.TestCase):
    def test_dynamic_offset(self):
        model = Linear([[1., -2.], [0., 0.]])
        x = [1., 3.]
        restored = quantize(x, "asymmetric").dequantize()
        expected = sum(a*b for a, b in zip(restored, model.channels[0].dequantize()))
        self.assertAlmostEqual(model(x)[0], expected)
        self.assertEqual(model([0., 0.]), [0., 0.])

    def test_scale_separation(self):
        model = Linear([[1000.], [0.01]])
        self.assertEqual(quantize([1000., 0.01]).codes[1], 0)
        self.assertAlmostEqual(model([1.])[1], 0.01)
        with self.assertRaises(ValueError):
            model([])
        with self.assertRaises(ValueError):
            Linear([[1.], []])
