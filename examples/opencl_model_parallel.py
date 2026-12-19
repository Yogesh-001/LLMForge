"""Two-layer MLP model-parallel OpenCL training proof of concept.

Weights and gradients are held by their owning device. Only the hidden
activation and its gradient cross device boundaries through host memory.
This is sequential model parallelism, not pipelining or a language model.
Run: python -m examples.opencl_model_parallel
"""
import argparse
import statistics
from time import perf_counter

import numpy as np
import pyopencl as cl

from llmforge.opencl_backend import KERNEL_SOURCE, gpu_devices

EXTRA = r"""
__kernel void relu(__global float *h, int n) {
    int i = get_global_id(0);
    if (i < n) h[i] = fmax(h[i], 0.0f);
}
__kernel void relu_backward(__global const float *h, __global float *dh, int n) {
    int i = get_global_id(0);
    if (i < n && h[i] <= 0.0f) dh[i] = 0.0f;
}
"""


def reference(x, y, w1, w2, lr):
    h = np.maximum(x @ w1, np.float32(0))
    pred = h @ w2
    dy = (pred - y) * np.float32(2 / y.size)
    dh = (dy @ w2.T) * (h > 0)
    dw1, dw2 = x.T @ dh, h.T @ dy
    return dict(h=h, pred=pred, dy=dy, dh=dh, dw1=dw1, dw2=dw2,
                w1=w1 - lr * dw1, w2=w2 - lr * dw2)


def loss(x, y, w1, w2):
    return float(np.mean((np.maximum(x @ w1, 0) @ w2 - y)**2))


class Runtime:
    def __init__(self, device):
        self.device = device
        self.ctx = cl.Context([device])
        self.q = cl.CommandQueue(self.ctx)
        self.program = cl.Program(self.ctx, KERNEL_SOURCE + EXTRA).build(options=["-DTILE=16"])
        self.kernels = {name: cl.Kernel(self.program, name) for name in
                        ("gemm", "relu", "relu_backward", "mse_grad", "sgd")}

    def buf(self, shape, initial=None):
        mf = cl.mem_flags
        if initial is not None:
            return cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR,
                             hostbuf=np.ascontiguousarray(initial, dtype=np.float32))
        return cl.Buffer(self.ctx, mf.READ_WRITE, int(np.prod(shape)) * 4)

    def gemm(self, a, b, c, m, n, k, ta=False, tb=False):
        pad = lambda v: ((v + 15) // 16) * 16
        self.kernels["gemm"](self.q, (pad(n), pad(m)), (16, 16), a, b, c,
                             *map(np.int32, (m, n, k, ta, tb)))

    def op(self, name, count, *args):
        self.kernels[name](self.q, (count,), None, *args, np.int32(count))

    def read(self, buf, shape):
        out = np.empty(shape, dtype=np.float32)
        cl.enqueue_copy(self.q, out, buf, is_blocking=True)
        return out

    def upload(self, buf, value):
        cl.enqueue_copy(self.q, buf, value, is_blocking=True)


class SplitMLP:
    def __init__(self, first, second, x, y, w1, w2):
        self.first, self.second = first, second
        self.split = first is not second
        self.x_shape, self.y_shape = x.shape, y.shape
        self.m, self.d = x.shape
        self.hidden, self.o = w2.shape
        m, d, h, o = self.m, self.d, self.hidden, self.o
        self.x = first.buf(x.shape, x)
        self.y = second.buf(y.shape, y)
        self.w1 = first.buf((d, h), w1)
        self.w2 = second.buf((h, o), w2)
        self.h1 = first.buf((m, h))
        self.h2 = second.buf((m, h)) if self.split else self.h1
        self.dh2 = second.buf((m, h))
        self.dh1 = first.buf((m, h)) if self.split else self.dh2
        self.pred = second.buf((m, o))
        self.dy = second.buf((m, o))
        self.dw1 = first.buf((d, h))
        self.dw2 = second.buf((h, o))
        self.stage = np.empty((m, h), np.float32) if self.split else None
        self.transfer_bytes = 0
        self.transfer_seconds = 0.0

    def transfer(self, source, src, target, dst):
        # Distinct OpenCL platforms require explicit host staging.
        begin = perf_counter()
        cl.enqueue_copy(source.q, self.stage, src, is_blocking=True)
        cl.enqueue_copy(target.q, dst, self.stage, is_blocking=True)
        self.transfer_seconds += perf_counter() - begin
        self.transfer_bytes += self.stage.nbytes

    def reset(self, w1, w2):
        self.finish()
        self.first.upload(self.w1, w1)
        self.second.upload(self.w2, w2)
        self.transfer_bytes = 0
        self.transfer_seconds = 0.0

    def step(self, lr):
        a, b = self.first, self.second
        m, d, h, o = self.m, self.d, self.hidden, self.o
        a.gemm(self.x, self.w1, self.h1, m, h, d)
        a.op("relu", m*h, self.h1)
        if self.split:
            self.transfer(a, self.h1, b, self.h2)
        b.gemm(self.h2, self.w2, self.pred, m, o, h)
        b.op("mse_grad", m*o, self.pred, self.y, self.dy)
        b.gemm(self.h2, self.dy, self.dw2, h, o, m, ta=True)
        b.gemm(self.dy, self.w2, self.dh2, m, h, o, tb=True)
        if self.split:
            self.transfer(b, self.dh2, a, self.dh1)
        a.op("relu_backward", m*h, self.h1, self.dh1)
        a.gemm(self.x, self.dh1, self.dw1, d, h, m, ta=True)
        # dH was calculated with the old W2. Both updates are now safe.
        a.op("sgd", d*h, self.w1, self.dw1, lr)
        b.op("sgd", h*o, self.w2, self.dw2, lr)

    def finish(self):
        self.first.q.finish()
        if self.split:
            self.second.q.finish()

    def weights(self):
        return (self.first.read(self.w1, (self.d, self.hidden)),
                self.second.read(self.w2, (self.hidden, self.o)))

    def audit(self, x, y, lr):
        w1, w2 = self.weights()
        expected = reference(x, y, w1, w2, lr)
        self.step(lr)
        self.finish()
        a, b = self.first, self.second
        actual = dict(h=a.read(self.h1, (self.m, self.hidden)),
                      pred=b.read(self.pred, self.y_shape),
                      dy=b.read(self.dy, self.y_shape),
                      dh=a.read(self.dh1, (self.m, self.hidden)),
                      dw1=a.read(self.dw1, (self.d, self.hidden)),
                      dw2=b.read(self.dw2, (self.hidden, self.o)))
        actual["w1"], actual["w2"] = self.weights()
        for name, value in actual.items():
            np.testing.assert_allclose(value, expected[name], rtol=2e-3, atol=3e-5,
                                       err_msg=f"same-state audit: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not (1 <= args.steps <= 300 and 2 <= args.repeats <= 7):
        parser.error("steps 1..300, repeats 2..7")
    devices = gpu_devices()
    amd = [d for d in devices if "AMD" in d.platform.name.upper()]
    intel = [d for d in devices if "INTEL" in d.platform.name.upper()]
    if len(amd) != 1 or len(intel) != 1:
        raise SystemExit("Expected one AMD and one Intel OpenCL GPU.")
    for device in (amd[0], intel[0]):
        if (device.max_work_group_size < 256 or min(device.max_work_item_sizes[:2]) < 16
                or device.local_mem_size < 2048):
            raise SystemExit("Unsupported 16x16 tile: " + device.name)
    ar, ir = Runtime(amd[0]), Runtime(intel[0])
    rng = np.random.default_rng(42)
    m, d, h, o = 128, 256, 256, 64
    random = lambda shape: rng.standard_normal(shape, dtype=np.float32)
    x = random((m, d))
    w1 = random((d, h)) / np.float32(np.sqrt(d))
    w2 = random((h, o)) / np.float32(np.sqrt(h))
    y = np.maximum(x @ (random((d, h)) / np.float32(np.sqrt(d))), 0) @ (
        random((h, o)) / np.float32(np.sqrt(h)))
    lr = np.float32(.15)
    trainers = {"AMD only": SplitMLP(ar, ar, x, y, w1, w2),
                "Intel only": SplitMLP(ir, ir, x, y, w1, w2),
                "AMD -> Intel": SplitMLP(ar, ir, x, y, w1, w2),
                "Intel -> AMD": SplitMLP(ir, ar, x, y, w1, w2)}
    print(f"Two-layer ReLU MLP: {d} -> {h} -> {o}; parameters={w1.size+w2.size}; batch={m}")
    print(f"Initial training MSE: {loss(x, y, w1, w2):.8f}")
    print("Fixed synthetic batch; measures training correctness, not generalization.")
    for name, model in trainers.items():
        model.audit(x, y, lr)
        print(f"{name}: initial same-state audit PASS")

    cw1, cw2 = w1.copy(), w2.copy()
    cpu_times = []
    for _ in range(args.repeats):
        cw1, cw2 = w1.copy(), w2.copy()
        begin = perf_counter()
        for _ in range(args.steps):
            result = reference(x, y, cw1, cw2, lr)
            cw1, cw2 = result["w1"], result["w2"]
        cpu_times.append((perf_counter() - begin)*1000/args.steps)
    print(f"NumPy median ms/step: {statistics.median(cpu_times):.4f} | final MSE={loss(x,y,cw1,cw2):.8f}")
    runs = {name: [] for name in trainers}
    for rep in range(args.repeats):
        order = list(trainers)
        if rep % 2:
            order.reverse()
        for name in order:
            model = trainers[name]
            model.reset(w1, w2)
            begin = perf_counter()
            for _ in range(args.steps):
                model.step(lr)
            model.finish()
            elapsed = (perf_counter() - begin)*1000/args.steps
            expected_bytes = 2*m*h*4*args.steps if model.split else 0
            assert model.transfer_bytes == expected_bytes
            a, b = model.weights()
            delta = max(float(np.max(np.abs(a-cw1))), float(np.max(np.abs(b-cw2))))
            mse = loss(x, y, a, b)
            np.testing.assert_allclose(mse, loss(x,y,cw1,cw2), rtol=2e-3, atol=2e-5)
            sync_ms = model.transfer_seconds*1000/args.steps
            runs[name].append((elapsed, sync_ms, mse, delta))
            model.audit(x, y, lr)
            print(f"repeat {rep+1} {name}: {elapsed:.4f} ms/step | "
                  f"MSE={mse:.8f} | final same-state audit PASS")
    med = {}
    for name, values in runs.items():
        elapsed, sync_ms, mse, delta = map(statistics.median, zip(*values))
        med[name] = elapsed
        print(f"{name}: median={elapsed:.4f} ms/step | blocking staging+wait={sync_ms:.4f} ms/step "
              f"| MSE={mse:.8f} | max CPU weight delta (median)={delta:.8g}")
    for name in ("AMD -> Intel", "Intel -> AMD"):
        print(f"{name} speedup vs AMD only: {med['AMD only']/med[name]:.3f}x")
    print(f"Split step transfers {2*m*h*4/1024:.0f} KiB logical payload "
          "(device->host->device for each tensor).")
    print("All same-state audits passed. This is model-parallel training, not an LLM or pipeline benchmark.")


if __name__ == "__main__":
    main()
