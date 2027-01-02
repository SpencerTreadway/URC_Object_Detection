# Bounding box depth estimation

The vectorized median matched the loop exactly on **100 unique boxes**. Mean latency fell from 4.777 to 0.336 ms per box, a **14.20× speedup** across this mix of sizes.

## Reproduce

Run from the repository root with NumPy installed.

```bash
python scripts/benchmark_depth.py --boxes 100 --repeats 5 --seed 42
```

Measured on 2027-01-01 on an ARM64 Mac running macOS 26.6.2, Python 3.12.16 and NumPy 2.5.4. The [benchmark](../scripts/benchmark_depth.py) runs on CPU without YOLO or camera hardware.

## Correctness and timing

The synthetic 640 × 480 aligned frame contains uniformly sampled unsigned 16-bit values from 1 through 5000 with a 10% probability of replacing each sample with zero. Each sensor unit represents 0.001 m. Both methods ignore zeros, take the median in sensor units and scale once. Maximum absolute disagreement was 0 m. [Unit tests](../tests/test_localization.py) also cover empty regions and independent hand-calculated medians.

The reference visits each pixel in Python. The [production estimator](../perception/localization.py) uses slicing and boolean indexing. Verification warms both methods on the same 20 boxes per size. Five passes alternate method order, timing each call with `perf_counter_ns`. Each row contains 100 timings per method. Overall statistics pool 500 timings per method. Speedup divides loop mean by NumPy mean.

| Width × height | Loop mean ms | Median ms | P95 ms | NumPy mean ms | Median ms | P95 ms | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 × 20 | 0.0455 | 0.0425 | 0.0519 | 0.0110 | 0.0094 | 0.0171 | 4.12× |
| 80 × 80 | 0.5369 | 0.5330 | 0.5810 | 0.0436 | 0.0435 | 0.0512 | 12.33× |
| 200 × 200 | 3.2481 | 3.2232 | 3.4573 | 0.2454 | 0.2468 | 0.2921 | 13.24× |
| 250 × 50 | 1.0039 | 0.9948 | 1.0834 | 0.0748 | 0.0751 | 0.0950 | 13.43× |
| 600 × 400 | 19.0490 | 18.8691 | 20.3917 | 1.3076 | 1.3293 | 1.5033 | 14.57× |
| Overall | 4.7767 | 0.9948 | 19.1347 | 0.3365 | 0.0751 | 1.4455 | 14.20× |

## Limits

Large boxes dominate the overall mean. Use the closest box size when estimating application cost. Timings exclude SDK calls, alignment, image loading, inference and foreground masking. Agreement on synthetic pixels establishes numerical equivalence for these inputs. A box containing mostly background can still yield the background's axial depth.
