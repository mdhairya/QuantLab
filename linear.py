"""Per-output-channel weights and dynamic activation quantization."""
from quantlab import quantize


class Linear:
    """Quantize each output row independently at construction."""

    def __init__(self, weights: list[list[float]]):
        if not weights or not weights[0]:
            raise ValueError("Empty matrix")
        self.width = len(weights[0])
        if any(len(row) != self.width for row in weights):
            raise ValueError("Ragged matrix")
        self.channels = [quantize(row) for row in weights]

    def __call__(self, features: list[float]) -> list[float]:
        """Accumulate centered integer products before rescaling."""
        if len(features) != self.width:
            raise ValueError("Incompatible feature count")
        x = quantize(features, "asymmetric")
        centered = [code - x.zero_point for code in x.codes]
        outputs = []
        for row in self.channels:
            acc = sum(a*b for a, b in zip(centered, row.codes))
            outputs.append(acc * x.scale * row.scale)
        return outputs
