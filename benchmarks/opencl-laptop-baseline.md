# Laptop OpenCL baseline (user-reported)

Windows laptop: Intel Core i5-8250U, 8 GB system RAM; Intel UHD Graphics 620
(OpenCL 3.0 NEO, 24 CUs, 64 KB local memory), AMD Radeon R7 M460 / Iceland
(OpenCL 2.0 AMD-APP 3075.13, 6 CUs, 2 GB global and 32 KB local memory).
Both devices reported FP16 support; FP16 arithmetic has not been validated.

The following timings were supplied from a real local run, not independently
re-executed in the development environment. All vector and GEMM checks passed.

## Vector addition

One million FP32 elements, one kernel timing: Intel 0.928662 ms,
AMD 0.405777 ms. Transfer times were not recorded.

## 512x512 FP32 GEMM

Random FP32 arrays, NumPy reference, 5 repetitions after warm-up.

| GPU | Kernel | Tile | Kernel median (ms) | End-to-end median (ms) |
|---|---|---:|---:|---:|
| Intel | Naive | 8 | 11.069122 | 12.232400 |
| Intel | Tiled | 8 | 7.894301 | 9.556900 |
| Intel | Naive | 16 | 10.384625 | 11.489000 |
| Intel | Tiled | 16 | 6.710723 | 7.801200 |
| AMD | Naive | 8 | 4.547111 | 7.862300 |
| AMD | Tiled | 8 | 2.689778 | 5.665900 |
| AMD | Naive | 16 | 4.305185 | 7.650100 |
| AMD | Tiled | 16 | 1.646223 | 4.399600 |

CPU NumPy median: 1.260600 ms. Maximum absolute difference from NumPy:
0.00021362305 for all eight cases; each passed rtol=1e-4, atol=1e-3.
AMD naive vs tiled at 16x16: 2.62x kernel-only speedup, 61.8% time reduction.
CPU was still faster than the best GPU end-to-end path. These measurements
do **not** establish a speedup for LLM training. The next experiment is
GPU-resident linear training with forward, backward, and parameter updates.
