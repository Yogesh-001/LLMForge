"""AdamW offload diagnostic on AMD + Intel OpenCL GPUs.

Synthetic fixed gradients; measures optimizer/storage cost, not LLM throughput.
Run: python -m examples.opencl_optimizer_offload
"""
import argparse
import gc
import statistics
from time import perf_counter

import numpy as np
import pyopencl as cl
from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_optimizer import (ADAMW_SOURCE, AdamW, BETA1, BETA2,
                                       EPSILON, corrections)

LR = np.float32(.003)
DECAY = np.float32(.01)


class GPUSide:
    def __init__(self, device):
        self.ctx = cl.Context([device])
        self.q = cl.CommandQueue(self.ctx)
        self.program = cl.Program(self.ctx, ADAMW_SOURCE).build()
        self.update = cl.Kernel(self.program, "adamw_update")

    def buf(self, value):
        return cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
                         hostbuf=np.ascontiguousarray(value))

    def zeros(self, n):
        buf = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, n*4)
        cl.enqueue_fill_buffer(self.q, buf, np.float32(0), 0, n*4).wait()
        return buf

    def read(self, buffer, host):
        cl.enqueue_copy(self.q, host, buffer, is_blocking=True)

    def write(self, buffer, host):
        cl.enqueue_copy(self.q, buffer, host, is_blocking=True)

    def adam(self, w, g, m, v, n, step):
        c1,c2 = corrections(step)
        self.update(self.q, (n,), None, w, g, m, v, LR, BETA1, BETA2,
                    c1, c2, EPSILON, DECAY, np.int32(n))
        self.q.finish()


def reference(w, g, steps):
    values = {"W": w.copy()}
    opt = AdamW(values, DECAY)
    history = {}
    for step in range(1,steps+1):
        values = opt.step(values, {"W": g}, LR)
        if step in (1,steps):
            history[step] = tuple(a.copy() for a in (values["W"], opt.m["W"], opt.v["W"]))
    return history


def trial(mode, amd, intel, initial, gradient, steps, expected):
    n = initial.size
    # AMD owns the compute-side weights and gradient in every mode.
    aw, ag = amd.buf(initial), amd.buf(gradient)
    stage = np.empty_like(initial) if mode != "resident" else None
    if mode == "resident":
        ow, og, om, ov = aw, ag, amd.zeros(n), amd.zeros(n)
        side = amd
    elif mode == "intel":
        side = intel
        ow, og = intel.buf(initial), intel.zeros(n)
        om, ov = intel.zeros(n), intel.zeros(n)
    else:
        values = {"W": initial.copy()}
        opt = AdamW(values, DECAY)
    times = []
    transfer = []
    for step in range(1, steps+1):
        begin = perf_counter()
        copy_seconds = 0.0
        if mode != "resident":
            t = perf_counter()
            amd.read(ag,stage)
            if mode == "intel":
                intel.write(og,stage)
            copy_seconds += perf_counter()-t
        if mode == "cpu":
            values = opt.step(values, {"W": stage}, LR)
            t = perf_counter()
            amd.write(aw,values["W"])
            copy_seconds += perf_counter()-t
        else:
            side.adam(ow,og,om,ov,n,step)
            if mode == "intel":
                t = perf_counter()
                intel.read(ow,stage)
                amd.write(aw,stage)
                copy_seconds += perf_counter()-t
        elapsed = (perf_counter()-begin)*1000
        # First step is warmup; audit both first and last outside timing.
        if step > 1:
            times.append(elapsed)
            transfer.append(copy_seconds*1000)
        if step in expected:
            actual = np.empty_like(initial)
            amd.read(aw,actual)
            ew, em, ev = expected[step]
            np.testing.assert_allclose(actual,ew,rtol=3e-4,atol=2e-6,err_msg=mode+" weights")
            if mode == "cpu":
                np.testing.assert_allclose(opt.m["W"],em,rtol=3e-4,atol=2e-8)
                np.testing.assert_allclose(opt.v["W"],ev,rtol=3e-4,atol=2e-8)
            else:
                side.read(om,actual)
                np.testing.assert_allclose(actual,em,rtol=3e-4,atol=2e-8,err_msg=mode+" first moment")
                side.read(ov,actual)
                np.testing.assert_allclose(actual,ev,rtol=3e-4,atol=2e-8,err_msg=mode+" second moment")
    return statistics.median(times), statistics.median(transfer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[1000000,5000000,10000000])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if any(n < 1000 or n > 25000000 for n in a.sizes) or not 3 <= a.steps <= 30 or not 2 <= a.repeats <= 5:
        p.error("sizes 1000..25000000; steps 3..30; repeats 2..5")
    devices = gpu_devices()
    ad = [d for d in devices if "AMD" in d.platform.name.upper()]
    it = [d for d in devices if "INTEL" in d.platform.name.upper()]
    if len(ad)!=1 or len(it)!=1:
        raise SystemExit("Expected one AMD and one Intel OpenCL GPU")
    amd,intel = GPUSide(ad[0]),GPUSide(it[0])
    print("AMD compute device:",ad[0].name)
    print("Intel optimizer device:",it[0].name)
    print("Fixed synthetic gradients; optimizer-only diagnostic, not full model training.")
    print("Memory below counts live parameter-related buffers, not driver or host temporary allocations.")
    rng = np.random.default_rng(42)
    for n in a.sizes:
        w = rng.standard_normal(n,dtype=np.float32)*np.float32(.1)
        g = rng.standard_normal(n,dtype=np.float32)*np.float32(.01)
        expected = reference(w,g,a.steps)
        print(f"\nParameters={n:,}; optimizer updates={a.steps}")
        print(f"Resident AMD: {16*n/1024**2:.1f} MiB AMD")
        print(f"CPU offload: {8*n/1024**2:.1f} MiB AMD + {16*n/1024**2:.1f} MiB host live arrays (minimum)")
        print(f"Intel offload: {8*n/1024**2:.1f} MiB AMD + {16*n/1024**2:.1f} MiB Intel + {4*n/1024**2:.1f} MiB staging")
        print(f"Offloaded logical gradient+weight traffic: {8*n/1024**2:.1f} MiB/update")
        runs = {m:[] for m in ("resident","cpu","intel")}
        for rep in range(a.repeats):
            order = list(runs)
            if rep%2: order.reverse()
            for mode in order:
                elapsed,copy = trial(mode,amd,intel,w,g,a.steps,expected)
                runs[mode].append((elapsed,copy))
                print(f"repeat {rep+1} {mode}: {elapsed:.3f} ms/update | transfers={copy:.3f} ms | weights+moments PASS")
                gc.collect()
        base = statistics.median(x[0] for x in runs["resident"])
        for mode,values in runs.items():
            elapsed,copy = map(statistics.median,zip(*values))
            print(f"{mode}: median={elapsed:.3f} ms/update | transfers={copy:.3f} ms | speedup={base/elapsed:.3f}x")
        del expected,w,g
    print("All first/final optimizer correctness checks passed.")


if __name__=="__main__":
    main()
