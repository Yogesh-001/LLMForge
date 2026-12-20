import importlib.util
import unittest
import numpy as np
from examples.opencl_attention_tool import task
from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_decoder import init_weights, objective, gradients, numpy_step, OpenCLDecoderTrainer, NAMES


class DecoderTests(unittest.TestCase):
    def test_gradients(self):
        ids=np.array([[0,1,2],[3,2,1]],np.int32)
        y=np.array([3,4],np.int32)
        w=init_weights(5,3,4,7)
        g=gradients(ids,y,w)
        for name in NAMES:
            idx=(0,1) if name.startswith("G") else (1,1)
            p={**w,name:w[name].copy()}; m={**w,name:w[name].copy()}
            eps=np.float32(.001)
            p[name][idx]+=eps; m[name][idx]-=eps
            fd=(objective(ids,y,p)["loss"]-objective(ids,y,m)["loss"])/(2*eps)
            self.assertAlmostEqual(float(g[name][idx]),float(fd),delta=4e-4,msg=name)

    def test_learning(self):
        (x,y),(xt,yt),vocab=task()
        w=init_weights(len(vocab),x.shape[1],24,48)
        before=objective(xt,yt,w)
        for _ in range(200):w=numpy_step(x,y,w,.1)
        after=objective(xt,yt,w)
        self.assertLess(after["loss"],before["loss"])
        self.assertGreater(after["accuracy"],before["accuracy"])

    def test_gpu_update_if_available(self):
        if importlib.util.find_spec("pyopencl") is None:self.skipTest("PyOpenCL not installed")
        import pyopencl as cl
        try:devices=gpu_devices()
        except cl.LogicError as exc:self.skipTest(str(exc))
        if not devices:self.skipTest("No OpenCL GPU")
        ids=np.array([[0,1,2],[3,2,1],[0,0,4]],np.int32); y=np.array([3,4,1],np.int32)
        w=init_weights(5,3,7,11)
        for device in devices:
            with self.subTest(device=device.name):
                tr=OpenCLDecoderTrainer(device,ids,y,w)
                for _ in range(3):
                    before=tr.weights(); g=gradients(ids,y,before); tr.step(.1)
                    after=tr.weights()
                    for name in NAMES:
                        np.testing.assert_allclose(tr._read(tr.g[name],tr.shapes[name]),g[name],rtol=1e-3,atol=1e-5)
                        np.testing.assert_allclose(after[name],before[name]-np.float32(.1)*g[name],rtol=3e-4,atol=2e-5)
