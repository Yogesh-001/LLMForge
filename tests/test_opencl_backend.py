import importlib.util
import unittest
import numpy as np
from llmforge.opencl_backend import reference_step, gpu_devices, OpenCLLinearTrainer


def inputs(shape=(17, 19, 13)):
    m, k, n = shape
    rng = np.random.default_rng(9)
    x = rng.normal(size=(m, k)).astype(np.float32)
    w = rng.normal(scale=0.1, size=(k, n)).astype(np.float32)
    y = rng.normal(size=(m, n)).astype(np.float32)
    return x, w, y


class ReferenceTests(unittest.TestCase):
    def test_gradient_finite_difference(self):
        x, w, target = inputs()
        result = reference_step(x, w, target, 0.2)
        eps = np.float32(0.001)
        plus, minus = w.copy(), w.copy()
        plus[3, 4] += eps
        minus[3, 4] -= eps
        finite = (np.mean((x @ plus - target) ** 2)
                  - np.mean((x @ minus - target) ** 2)) / (2 * eps)
        self.assertAlmostEqual(float(result.dw[3, 4]), float(finite), delta=0.0003)
        plus, minus = x.copy(), x.copy()
        plus[2, 3] += eps
        minus[2, 3] -= eps
        finite = (np.mean((plus @ w - target) ** 2)
                  - np.mean((minus @ w - target) ** 2)) / (2 * eps)
        self.assertAlmostEqual(float(result.dx[2, 3]), float(finite), delta=0.0003)

    def test_reduces_loss(self):
        x, w, target = inputs()
        first = reference_step(x, w, target, 0.2)
        updated = first.weights
        for _ in range(30):
            updated = reference_step(x, updated, target, 0.2).weights
        self.assertLess(float(np.mean((x @ updated - target)**2)), first.loss)

    def test_invalid_shape_and_lr(self):
        x, w, target = inputs()
        with self.assertRaises(ValueError):
            reference_step(x, w, target[:, :-1], 0.2)
        with self.assertRaises(ValueError):
            reference_step(x, w, target, float("nan"))


class GPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("pyopencl") is None:
            raise unittest.SkipTest("PyOpenCL not installed")
        import pyopencl as cl
        try:
            cls.devices = gpu_devices()
        except cl.LogicError as exc:
            raise unittest.SkipTest(f"OpenCL runtime unavailable: {exc}")
        if not cls.devices:
            raise unittest.SkipTest("No OpenCL GPU")

    def test_rectangular_forward_backward_and_sgd(self):
        for device in self.devices:
            for tile in (8, 16):
                if (tile * tile > device.max_work_group_size
                        or min(device.max_work_item_sizes[:2]) < tile
                        or 2 * tile * tile * 4 > device.local_mem_size):
                    continue
                for shape in ((17, 19, 13), (32, 32, 32)):
                    with self.subTest(device=device.name, tile=tile, shape=shape):
                        x, w, target = inputs(shape)
                        trainer = OpenCLLinearTrainer(device, x, w, target, tile)
                        first = reference_step(x, w, target, 0.2)
                        trainer.step(0.2)
                        actual = trainer.snapshot()
                        for name in ("prediction", "dx", "dw", "weights"):
                            np.testing.assert_allclose(getattr(actual, name),
                                                       getattr(first, name),
                                                       rtol=1e-4, atol=1e-5)
                        baseline = first.weights
                        for _ in range(5):
                            trainer.step(0.2)
                            baseline = reference_step(x, baseline, target, 0.2).weights
                        np.testing.assert_allclose(trainer.weights(), baseline,
                                                   rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
