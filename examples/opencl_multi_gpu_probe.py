"""Probe cross-platform GPU scheduling and explicit host-staged transfers.

Run: python -m examples.opencl_multi_gpu_probe
This is a diagnostic, not a distributed model training benchmark.
"""
import argparse
import statistics
from time import perf_counter

import numpy as np
import pyopencl as cl

from llmforge.opencl_backend import KERNEL_SOURCE, gpu_devices


class DeviceWork:
    def __init__(self, device, a, b, tile=16):
        self.device = device
        self.ctx = cl.Context([device])
        self.q = cl.CommandQueue(self.ctx)
        self.n = a.shape[0]
        self.tile = tile
        mf = cl.mem_flags
        self.a = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
        self.b = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
        self.c = cl.Buffer(self.ctx, mf.WRITE_ONLY, a.nbytes)
        self.program = cl.Program(self.ctx, KERNEL_SOURCE).build(options=[f"-DTILE={tile}"])
        self.kernel = cl.Kernel(self.program, "gemm")

    def enqueue(self, count):
        n, tile = self.n, self.tile
        padded = ((n + tile - 1) // tile) * tile
        for _ in range(count):
            self.kernel(self.q, (padded, padded), (tile, tile),
                        self.a, self.b, self.c, *map(np.int32, (n, n, n, 0, 0)))
        self.q.flush()

    def verify(self, expected):
        out = np.empty_like(expected)
        cl.enqueue_copy(self.q, out, self.c, is_blocking=True)
        np.testing.assert_allclose(out, expected, rtol=2e-3, atol=2e-3)


def timed_work(workers, counts, parallel):
    start = perf_counter()
    for w, count in zip(workers, counts):
        if count:
            w.enqueue(count)
            if not parallel:
                w.q.finish()
    if parallel:
        for w, count in zip(workers, counts):
            if count:
                w.q.finish()
    return (perf_counter() - start) * 1000


def transfers(source, destination, size, repeats):
    """Measure blocking device->host->device; verify target after timing."""
    original = np.arange(size // 4, dtype=np.float32)
    staging = np.empty_like(original)
    mf = cl.mem_flags
    src = cl.Buffer(source.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=original)
    dst = cl.Buffer(destination.ctx, mf.READ_WRITE, size)

    def run():
        begin = perf_counter()
        cl.enqueue_copy(source.q, staging, src, is_blocking=True)
        middle = perf_counter()
        cl.enqueue_copy(destination.q, dst, staging, is_blocking=True)
        end = perf_counter()
        return (middle - begin) * 1000, (end - middle) * 1000, (end - begin) * 1000

    run()
    values = [run() for _ in range(repeats)]
    cl.enqueue_copy(destination.q, staging, dst, is_blocking=True)
    np.testing.assert_array_equal(staging, original)
    read, write, total = map(statistics.median, zip(*values))
    print(f"  {size / 1024:8.0f} KiB | read={read:.3f} ms write={write:.3f} ms "
          f"total={total:.3f} ms | payload={size / (total / 1000) / 1024**2:.1f} MiB/s | PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20, help="matmuls per device in equal split")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not (16 <= args.size <= 1024 and 2 <= args.steps <= 100 and 3 <= args.repeats <= 10):
        parser.error("size 16..1024, steps 2..100, repeats 3..10")
    devices = gpu_devices()
    if len(devices) != 2:
        raise SystemExit(f"This probe expects exactly two GPUs; found {[d.name for d in devices]}")
    for i, device in enumerate(devices):
        print(f"GPU {i}: {device.name} | platform={device.platform.name} "
              f"| unified={bool(device.host_unified_memory)}")
        if (device.max_work_group_size < 256 or min(device.max_work_item_sizes[:2]) < 16
                or device.local_mem_size < 2048):
            raise SystemExit("16x16 tile unsupported by " + device.name)

    rng = np.random.default_rng(42)
    a = rng.standard_normal((args.size, args.size), dtype=np.float32)
    b = rng.standard_normal(a.shape, dtype=np.float32)
    expected = a @ b
    workers = [DeviceWork(d, a, b) for d in devices]
    for w in workers:
        w.enqueue(2)
        w.q.finish()
        w.verify(expected)
    total = args.steps * 2
    print(f"Matrix {args.size}x{args.size}; {total} identical GEMMs per timed trial")
    # Equal total compute for each single-GPU and split trial.
    modes = {"gpu0": ((total, 0), False), "gpu1": ((0, total), False),
             "sequential split": ((args.steps, args.steps), False),
             "concurrent equal": ((args.steps, args.steps), True)}
    samples = {name: [] for name in modes}
    for repeat in range(args.repeats):
        order = list(modes)
        if repeat % 2:
            order.reverse()
        for name in order:
            counts, parallel = modes[name]
            samples[name].append(timed_work(workers, counts, parallel))
    medians = {name: statistics.median(times) for name, times in samples.items()}
    # Account for unequal throughput, keeping the same total work.
    t0, t1 = medians["gpu0"], medians["gpu1"]
    n0 = max(1, min(total - 1, round(total * t1 / (t0 + t1))))
    weighted = (n0, total - n0)
    # Repeat the single-GPU baselines alongside the tuned split.
    extra = {"gpu0": modes["gpu0"], "gpu1": modes["gpu1"], "concurrent weighted": (weighted, True)}
    extra_samples = {name: [] for name in extra}
    for repeat in range(args.repeats):
        order = list(extra)
        if repeat % 2:
            order.reverse()
        for name in order:
            counts, parallel = extra[name]
            extra_samples[name].append(timed_work(workers, counts, parallel))
    tuned = {name: statistics.median(times) for name, times in extra_samples.items()}
    for w in workers:
        w.verify(expected)
    for name, ms in medians.items():
        print(f"{name}: {ms:.3f} ms")
    print(f"Equal split speedup vs sequential split: {medians['sequential split']/medians['concurrent equal']:.3f}x")
    print(f"Equal split speedup vs fastest single GPU: {min(t0,t1)/medians['concurrent equal']:.3f}x")
    print(f"Weighted split counts: {weighted}")
    for name, ms in tuned.items():
        print(f"Tuned trial {name}: {ms:.3f} ms")
    print(f"Weighted speedup vs tuned single-GPU baseline: {min(tuned['gpu0'],tuned['gpu1'])/tuned['concurrent weighted']:.3f}x")
    print("GEMM correctness: PASS")
    print("Host-staged transfer tests (blocking, ordinary NumPy memory):")
    for source, destination in (workers, workers[::-1]):
        print(f"{source.device.name} -> {destination.device.name}")
        for size in (64 * 1024, 1024**2, 4 * 1024**2, 16 * 1024**2):
            transfers(source, destination, size, args.repeats)
    print("All checks passed. Concurrency and transfers are measured, not model parallel training.")


if __name__ == "__main__":
    main()
