# QuantLab

Compare symmetric and asymmetric per-tensor INT8 quantization of seeded model-like weights. Quantization rounds to a scale-adjusted grid with an integer zero point. Dequantization reconstructs approximate floating-point weights to measure MAE, RMSE and maximum error.

Use Python 3.11+ with no extra dependencies. Run `python quantlab.py` for measured errors and `python -m unittest discover -v` for verification. The seeded 256-weight demo measured RMSE 0.00259 (symmetric) and 0.00195 (asymmetric).

`quantlab.py` has the quantizers and runnable example. `test_quantlab.py` covers exact grid points, error bounds, zero and invalid inputs. Byte comparisons cover packed weights only and exclude scales, zero points, and container overhead. This is numerical reconstruction, with no hardware inference, model accuracy estimate, or speedup claim.

## add per-channel INT8 linear inference

A separate symmetric weight scale per output keeps small rows from rounding to zero under a shared scale. For each input vector compute an affine activation scale and zero point z. Sum (x_code - z) times weight_code in Python integers, then multiply by both scales. This bias-free reference uses unbounded accumulators and models no hardware overflow.

Run with Python 3.10+ from the repository root.

~~~sh
python -c "from linear import Linear; print(Linear([[1000.],[0.01]])([1.]))"
python -m unittest
~~~
