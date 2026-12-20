"""Fixed-context token prediction with custom OpenCL forward/backward kernels.

An experimental, one-hidden-layer neural model with one-hot context features,
tanh, stable softmax cross-entropy and SGD. It predicts a token from past
tokens only. This is deliberately not a Transformer, pretrained LLM,
or generalized tool-calling model.
"""
import numpy as np

from .opencl_backend import KERNEL_SOURCE, OpenCLLinearTrainer, _matrix, _lr

TOKEN_SOURCE = KERNEL_SOURCE + r"""
__kernel void activate(__global const float *x, __global float *h, int size) {
    int i = get_global_id(0);
    if (i < size) h[i] = tanh(x[i]);
}
__kernel void activation_grad(__global const float *h, __global float *dh, int size) {
    int i = get_global_id(0);
    if (i < size) dh[i] = dh[i] * (1.0f - h[i] * h[i]);
}
__kernel void ce_gradient(__global const float *z, __global const int *labels,
                          __global float *dz, int rows, int cols) {
    int r = get_global_id(0);
    if (r >= rows) return;
    int base = r * cols;
    float mx = z[base];
    for (int c = 1; c < cols; ++c) mx = fmax(mx, z[base+c]);
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) sum += exp(z[base+c] - mx);
    for (int c = 0; c < cols; ++c) {
        float p = exp(z[base+c] - mx) / sum;
        dz[base+c] = (p - (c == labels[r] ? 1.0f : 0.0f)) / (float)rows;
    }
}
"""


def _validate(x, labels, w1, w2):
    x, w1, w2 = _matrix("x", x), _matrix("w1", w1), _matrix("w2", w2)
    labels = np.asarray(labels)
    if labels.dtype.kind not in "iu" or labels.shape != (len(x),):
        raise ValueError("Labels must be a one-dimensional integer array")
    if x.shape[1] != w1.shape[0] or w1.shape[1] != w2.shape[0]:
        raise ValueError("Incompatible weight shapes")
    if labels.min() < 0 or labels.max() >= w2.shape[1]:
        raise ValueError("Target token ID outside vocabulary")
    if max(x.size, w1.size, w2.size, len(x)*w1.shape[1], len(x)*w2.shape[1]) > np.iinfo(np.int32).max:
        raise ValueError("Tensor too large for 32-bit kernel indexing")
    return x, labels.astype(np.int32), w1, w2


def logits(x, w1, w2):
    return np.tanh(x @ w1) @ w2


def evaluate(x, labels, w1, w2):
    x, labels, w1, w2 = _validate(x, labels, w1, w2)
    z = logits(x, w1, w2)
    shifted = z - z.max(axis=1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(x)), labels]
    return {"loss": float(losses.mean()), "accuracy": float((z.argmax(axis=1) == labels).mean()),
            "examples": len(x)}


def numpy_step(x, labels, w1, w2, lr):
    """Reference update on prevalidated matrices, no metrics inside timed loop."""
    h = np.tanh(x @ w1)
    z = h @ w2
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(x)), labels] -= 1
    dz = p / np.float32(len(x))
    dw2 = h.T @ dz
    dh = (dz @ w2.T) * (1 - h*h)
    dw1 = x.T @ dh
    return w1 - lr*dw1, w2 - lr*dw2


class OpenCLTokenTrainer:
    """Fixed-batch model: all tensors retained on device during training.

    Reuses the OpenCL tiled GEMM implementation. A separate prediction
    snapshot transfers weights to NumPy for held-out metric calculation.
    """

    def __init__(self, device, x, labels, w1, w2, tile=16):
        import pyopencl as cl
        x, labels, w1, w2 = _validate(x, labels, w1, w2)
        if (tile not in (8, 16) or tile*tile > device.max_work_group_size
                or min(device.max_work_item_sizes[:2]) < tile
                or 2*tile*tile*4 > device.local_mem_size):
            raise ValueError("Unsupported tile")
        self.cl, self.tile = cl, tile
        self.b, self.d = x.shape
        self.h, self.v = w2.shape
        self.context = cl.Context([device])
        self.queue = cl.CommandQueue(self.context)
        self.program = cl.Program(self.context, TOKEN_SOURCE).build(options=[f"-DTILE={tile}"])
        self.gemm = cl.Kernel(self.program, "gemm")
        self.activate = cl.Kernel(self.program, "activate")
        self.activation_grad = cl.Kernel(self.program, "activation_grad")
        self.ce = cl.Kernel(self.program, "ce_gradient")
        self.sgd = cl.Kernel(self.program, "sgd")
        mf = cl.mem_flags
        def input_buffer(value, writable=False):
            return cl.Buffer(self.context, (mf.READ_WRITE if writable else mf.READ_ONLY)
                             | mf.COPY_HOST_PTR, hostbuf=value)
        def empty(size):
            return cl.Buffer(self.context, mf.READ_WRITE, size*4)
        self.x, self.labels = input_buffer(x), input_buffer(labels)
        self.w1, self.w2 = input_buffer(w1, True), input_buffer(w2, True)
        self.a, self.hidden = empty(self.b*self.h), empty(self.b*self.h)
        self.z, self.dz = empty(self.b*self.v), empty(self.b*self.v)
        self.dh = empty(self.b*self.h)
        self.dw1, self.dw2 = empty(self.d*self.h), empty(self.h*self.v)

    # Identical GEMM calling convention and boundary padding as the linear backend.
    _matmul = OpenCLLinearTrainer._matmul
    _read = OpenCLLinearTrainer._read
    finish = OpenCLLinearTrainer.finish

    def step(self, learning_rate):
        lr = _lr(learning_rate)
        b, d, h, v = self.b, self.d, self.h, self.v
        self._matmul(self.x, self.w1, self.a, b, h, d)
        self.activate(self.queue, (b*h,), None, self.a, self.hidden, np.int32(b*h))
        self._matmul(self.hidden, self.w2, self.z, b, v, h)
        self.ce(self.queue, (b,), None, self.z, self.labels, self.dz, np.int32(b), np.int32(v))
        self._matmul(self.hidden, self.dz, self.dw2, h, v, b, transpose_a=True)
        self._matmul(self.dz, self.w2, self.dh, b, h, v, transpose_b=True)
        self.activation_grad(self.queue, (b*h,), None, self.hidden, self.dh, np.int32(b*h))
        self._matmul(self.x, self.dh, self.dw1, d, h, b, transpose_a=True)
        self.sgd(self.queue, (d*h,), None, self.w1, self.dw1, lr, np.int32(d*h))
        self.sgd(self.queue, (h*v,), None, self.w2, self.dw2, lr, np.int32(h*v))

    def weights(self):
        return self._read(self.w1, (self.d, self.h)), self._read(self.w2, (self.h, self.v))

    def reset_weights(self, w1, w2):
        w1, w2 = _matrix("w1", w1), _matrix("w2", w2)
        if w1.shape != (self.d, self.h) or w2.shape != (self.h, self.v):
            raise ValueError("Incorrect reset weight shapes")
        self.cl.enqueue_copy(self.queue, self.w1, w1, is_blocking=True)
        self.cl.enqueue_copy(self.queue, self.w2, w2, is_blocking=True)
