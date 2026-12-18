import importlib.util
import unittest
import numpy as np

from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_token import OpenCLTokenTrainer, evaluate, numpy_step
from examples.opencl_tool_token import build_task


class TokenTests(unittest.TestCase):
    def test_synthetic_holdout_learns(self):
        (x, y), (xt, yt), vocabulary = build_task()
        rng = np.random.default_rng(21)
        w1 = rng.normal(scale=0.1, size=(x.shape[1], 32)).astype(np.float32)
        w2 = rng.normal(scale=0.1, size=(32, len(vocabulary))).astype(np.float32)
        initial = evaluate(xt, yt, w1, w2)
        for _ in range(200):
            w1, w2 = numpy_step(x, y, w1, w2, np.float32(.35))
        final = evaluate(xt, yt, w1, w2)
        self.assertLess(final["loss"], initial["loss"])
        self.assertGreater(final["accuracy"], initial["accuracy"])

    def test_gradient_finite_difference(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(5, 7)).astype(np.float32)
        w1 = rng.normal(scale=.1, size=(7, 3)).astype(np.float32)
        w2 = rng.normal(scale=.1, size=(3, 5)).astype(np.float32)
        y = np.arange(5, dtype=np.int32)
        lr = np.float32(.2)
        a, b = numpy_step(x, y, w1, w2, lr)
        eps = np.float32(.001)
        plus, minus = w1.copy(), w1.copy()
        plus[2, 1] += eps
        minus[2, 1] -= eps
        fd = (evaluate(x, y, plus, w2)["loss"] - evaluate(x, y, minus, w2)["loss"])/(2*eps)
        self.assertAlmostEqual(float((w1[2,1]-a[2,1])/lr), float(fd), delta=.0002)
        plus, minus = w2.copy(), w2.copy()
        plus[1, 3] += eps
        minus[1, 3] -= eps
        fd = (evaluate(x, y, w1, plus)["loss"] - evaluate(x, y, w1, minus)["loss"])/(2*eps)
        self.assertAlmostEqual(float((w2[1,3]-b[1,3])/lr), float(fd), delta=.0002)

    def test_gpu_update_if_available(self):
        if importlib.util.find_spec("pyopencl") is None:
            self.skipTest("PyOpenCL not installed")
        import pyopencl as cl
        try:
            devices = gpu_devices()
        except cl.LogicError as e:
            self.skipTest(str(e))
        if not devices:
            self.skipTest("No OpenCL GPU")
        rng = np.random.default_rng(5)
        x = rng.normal(size=(17, 19)).astype(np.float32)
        w1 = rng.normal(scale=.05, size=(19, 13)).astype(np.float32)
        w2 = rng.normal(scale=.05, size=(13, 11)).astype(np.float32)
        y = rng.integers(0, 11, size=17, dtype=np.int32)
        for device in devices:
            with self.subTest(device=device.name):
                trainer = OpenCLTokenTrainer(device, x, y, w1, w2)
                a, b = w1, w2
                for _ in range(5):
                    trainer.step(.2)
                    a, b = numpy_step(x, y, a, b, np.float32(.2))
                for actual, expected in zip(trainer.weights(), (a, b)):
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
