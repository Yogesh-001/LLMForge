"""GPU-resident FP32 linear-layer training on OpenCL 1.2+.

This deliberately small backend is independent of PyTorch. It is not yet an
autograd or Transformer backend. All tensors are row-major float32 matrices.
"""
from dataclasses import dataclass
import math
import numpy as np

KERNEL_SOURCE = r"""
#ifndef TILE
#define TILE 16
#endif

__kernel void gemm(
    __global const float *a, __global const float *b,
    __global float *c, const int m, const int n, const int k,
    const int trans_a, const int trans_b
) {
    int col = get_global_id(0);
    int row = get_global_id(1);
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    __local float at[TILE][TILE];
    __local float bt[TILE][TILE];
    float sum = 0.0f;

    for (int start = 0; start < k; start += TILE) {
        int ak = start + lx;
        int bk = start + ly;
        at[ly][lx] = (row < m && ak < k)
            ? a[trans_a ? ak * m + row : row * k + ak] : 0.0f;
        bt[ly][lx] = (col < n && bk < k)
            ? b[trans_b ? col * k + bk : bk * n + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int j = 0; j < TILE; ++j) {
            sum += at[ly][j] * bt[j][lx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

__kernel void mse_grad(
    __global const float *prediction, __global const float *target,
    __global float *dy, const int count
) {
    int i = get_global_id(0);
    if (i < count) {
        dy[i] = 2.0f * (prediction[i] - target[i]) / (float)count;
    }
}

__kernel void sgd(
    __global float *w, __global const float *dw,
    const float learning_rate, const int count
) {
    int i = get_global_id(0);
    if (i < count) {
        w[i] -= learning_rate * dw[i];
    }
}
"""


def _matrix(name, value):
    value = np.ascontiguousarray(value, dtype=np.float32)
    if value.ndim != 2 or not all(value.shape) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a nonempty, finite matrix")
    return value


def _inputs(x, w, target):
    x, w, target = _matrix("x", x), _matrix("w", w), _matrix("target", target)
    if x.shape[1] != w.shape[0] or target.shape != (x.shape[0], w.shape[1]):
        raise ValueError("Incompatible x, w and target shapes")
    # Kernel indices are signed 32-bit. Reject unsafe address arithmetic.
    if max(x.size, w.size, target.size) > np.iinfo(np.int32).max:
        raise ValueError("Matrix too large for 32-bit kernel indexing")
    return x, w, target


def _lr(value):
    if not math.isfinite(value) or value <= 0 or value > np.finfo(np.float32).max:
        raise ValueError("Learning rate must be finite and positive")
    return np.float32(value)


@dataclass
class LinearStep:
    prediction: np.ndarray
    dx: np.ndarray
    dw: np.ndarray
    weights: np.ndarray
    loss: float


def reference_step(x, weights, target, learning_rate):
    """Independent NumPy forward, MSE backward and SGD update."""
    x, weights, target = _inputs(x, weights, target)
    lr = _lr(learning_rate)
    prediction, dx, dw, updated = numpy_step(x, weights, target, lr)
    return LinearStep(prediction, dx, dw, updated,
                      float(np.mean((prediction - target) ** 2)))


def numpy_step(x, weights, target, learning_rate):
    """Compute the same work as one GPU step on prevalidated FP32 arrays.

    No loss reduction, validation, or transfers inside this benchmark path.
    """
    prediction = x @ weights
    dy = (prediction - target) * np.float32(2.0 / prediction.size)
    dx = dy @ weights.T
    dw = x.T @ dy
    updated = weights - learning_rate * dw
    return prediction, dx, dw, updated


def gpu_devices():
    """List GPU devices. Do not silently fall back to the CPU."""
    import pyopencl as cl
    return [device for platform in cl.get_platforms()
            for device in platform.get_devices()
            if device.type & cl.device_type.GPU]


class OpenCLLinearTrainer:
    """Fixed full-batch, no-bias linear model; weights/gradients stay on GPU.

    Commands use one in-order queue, avoiding implicit event dependencies.
    A step computes forward, MSE gradient, dX, dW, then updates W.
    Snapshot() explicitly transfers the previous step's outputs for testing.
    """

    def __init__(self, device, x, weights, target, tile=16):
        import pyopencl as cl
        self.cl = cl
        x, weights, target = _inputs(x, weights, target)
        if (tile not in (8, 16) or tile * tile > device.max_work_group_size
                or min(device.max_work_item_sizes[:2]) < tile
                or 2 * tile * tile * 4 > device.local_mem_size):
            raise ValueError("Requested tile is unsupported by this device")
        self.tile = tile
        self.m, self.k = x.shape
        self.n = weights.shape[1]
        self.target = target.copy()
        self.context = cl.Context([device])
        self.queue = cl.CommandQueue(self.context)
        self.program = cl.Program(self.context, KERNEL_SOURCE).build(
            options=[f"-DTILE={tile}"])
        self.gemm = cl.Kernel(self.program, "gemm")
        self.mse_grad = cl.Kernel(self.program, "mse_grad")
        self.sgd = cl.Kernel(self.program, "sgd")
        mf = cl.mem_flags
        self.x = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x)
        self.w = cl.Buffer(self.context, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=weights)
        self.y_true = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target)
        self.y = cl.Buffer(self.context, mf.READ_WRITE, target.nbytes)
        self.dy = cl.Buffer(self.context, mf.READ_WRITE, target.nbytes)
        self.dx = cl.Buffer(self.context, mf.READ_WRITE, x.nbytes)
        self.dw = cl.Buffer(self.context, mf.READ_WRITE, weights.nbytes)
        self.steps = 0

    def _matmul(self, a, b, out, m, n, k, transpose_a=False, transpose_b=False):
        tile = self.tile
        padded = lambda v: ((v + tile - 1) // tile) * tile
        return self.gemm(self.queue, (padded(n), padded(m)), (tile, tile), a, b, out,
                         *map(np.int32, (m, n, k, transpose_a, transpose_b)))

    def step(self, learning_rate):
        """Enqueue a full training step; no host tensor copies."""
        lr = _lr(learning_rate)
        m, n, k = self.m, self.n, self.k
        self._matmul(self.x, self.w, self.y, m, n, k)
        self.mse_grad(self.queue, (m * n,), None, self.y, self.y_true, self.dy,
                      np.int32(m * n))
        self._matmul(self.dy, self.w, self.dx, m, k, n, transpose_b=True)
        self._matmul(self.x, self.dy, self.dw, k, n, m, transpose_a=True)
        self.sgd(self.queue, (k * n,), None, self.w, self.dw, lr, np.int32(k * n))
        self.steps += 1

    def finish(self):
        self.queue.finish()

    def reset_weights(self, weights):
        weights = _matrix("weights", weights)
        if weights.shape != (self.k, self.n):
            raise ValueError("Weight shape mismatch")
        self.cl.enqueue_copy(self.queue, self.w, weights, is_blocking=True)
        self.steps = 0

    def _read(self, buffer, shape):
        out = np.empty(shape, dtype=np.float32)
        self.cl.enqueue_copy(self.queue, out, buffer, is_blocking=True)
        return out

    def weights(self):
        return self._read(self.w, (self.k, self.n))

    def snapshot(self):
        """Results of the last training step; prediction/gradients are pre-update."""
        if self.steps == 0:
            raise RuntimeError("Call step first")
        y = self._read(self.y, (self.m, self.n))
        dx = self._read(self.dx, (self.m, self.k))
        dw = self._read(self.dw, (self.k, self.n))
        return LinearStep(y, dx, dw, self.weights(),
                          float(np.mean((y - self.target) ** 2)))
