import unittest
import importlib.util
import numpy as np
from llmforge.opencl_attention import init_weights, objective, gradients, numpy_step, OpenCLAttentionTrainer, NAMES
from llmforge.opencl_backend import gpu_devices
from examples.opencl_attention_tool import task


class AttentionTests(unittest.TestCase):
    def test_all_parameter_gradients(self):
        ids=np.array([[0,1,2],[3,2,1]],dtype=np.int32)
        labels=np.array([3,4],dtype=np.int32)
        w=init_weights(5,3,4)
        g=gradients(ids,labels,w)
        for name in NAMES:
            idx=(1,1)
            plus={**w,name:w[name].copy()}
            minus={**w,name:w[name].copy()}
            eps=np.float32(.001)
            plus[name][idx]+=eps
            minus[name][idx]-=eps
            fd=(objective(ids,labels,plus)["loss"]-objective(ids,labels,minus)["loss"])/(2*eps)
            self.assertAlmostEqual(float(g[name][idx]),float(fd),delta=2e-4,msg=name)

    def test_learning(self):
        (x,y),(xt,yt),vocab=task()
        w=init_weights(len(vocab),x.shape[1],24)
        before=objective(xt,yt,w)
        for _ in range(300):w=numpy_step(x,y,w,.4)
        after=objective(xt,yt,w)
        self.assertLess(after["loss"],before["loss"])
        self.assertGreater(after["accuracy"],before["accuracy"])

    def test_gpu_update_if_available(self):
        if importlib.util.find_spec("pyopencl") is None:self.skipTest("PyOpenCL not installed")
        import pyopencl as cl
        try:devices=gpu_devices()
        except cl.LogicError as exc:self.skipTest(str(exc))
        if not devices:self.skipTest("No OpenCL GPU")
        ids=np.array([[0,1,2],[3,2,1],[0,0,4]],dtype=np.int32)
        labels=np.array([3,4,1],dtype=np.int32)
        w=init_weights(5,3,7)
        for device in devices:
            with self.subTest(device=device.name):
                tr=OpenCLAttentionTrainer(device,ids,labels,w)
                expected=w
                for _ in range(5):
                    expected=numpy_step(ids,labels,expected,.2)
                    tr.step(.2)
                for name,actual in tr.weights().items():
                    np.testing.assert_allclose(actual,expected[name],rtol=2e-4,atol=2e-5)
