"""Per-tensor affine INT8 quantization for educational experiments."""
from array import array
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from random import Random
import struct


@dataclass
class Quantized:
    codes: array
    scale: float
    zero_point: int

    def dequantize(self):
        return [(code - self.zero_point) * self.scale for code in self.codes]


def quantize(values, mode="symmetric"):
    values = list(map(float, values))
    if not values or any(not isfinite(value) for value in values):
        raise ValueError("Expected nonempty finite weights")
    if mode == "symmetric":
        low, high = -127, 127
        peak = max(map(abs, values))
        scale = peak / 127 or peak or 1.0
        zero = 0
    elif mode == "asymmetric":
        low, high = -128, 127
        minimum, maximum = min(0, min(values)), max(0, max(values))
        scale = maximum / 255 - minimum / 255 or max(maximum, -minimum) or 1.0
        zero = max(low, min(high, round(low - minimum / scale)))
    else:
        raise ValueError("Expected symmetric or asymmetric")
    codes = array("b", (min(high, max(low, round(x / scale) + zero)) for x in values))
    return Quantized(codes, scale, zero)


def measure(values, quantized):
    restored = quantized.dequantize()
    if len(values) != len(restored) or not restored:
        raise ValueError("Weight counts must match")
    errors = [abs(a - b) for a, b in zip(values, restored)]
    return {"max_error": max(errors), "mae": fsum(errors) / len(errors),
            "rmse": sqrt(fsum(e * e for e in errors) / len(errors)),
            "float32_weight_bytes": len(values) * struct.calcsize("<f"),
            "int8_weight_bytes": len(quantized.codes) * quantized.codes.itemsize}


if __name__ == "__main__":
    rng = Random(9)
    weights = array("f", (rng.gauss(0.15, 0.3) for _ in range(256)))
    for mode in ("symmetric", "asymmetric"):
        print(mode, measure(weights, quantize(weights, mode)))
