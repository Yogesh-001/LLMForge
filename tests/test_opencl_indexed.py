import importlib.util
import unittest
import numpy as np
from llmforge.opencl_decoder import init_weights,gradients,OpenCLDecoderTrainer,NAMES
from llmforge.opencl_backend import gpu_devices


class IndexedTests(unittest.TestCase):
    def test_indexed_gradient_repeated_padding_and_absent_ids(self):
        if importlib.util.find_spec("pyopencl") is None:self.skipTest("PyOpenCL not installed")
        import pyopencl as cl
        try:devices=gpu_devices()
        except cl.LogicError as e:self.skipTest(str(e))
        if not devices:self.skipTest("No GPU")
        x=np.array([[0,0,1,2],[1,1,1,2],[4,0,4,2]],np.int32)
        y=np.array([3,4,6],np.int32)
        w=init_weights(9,4,7,11)
        for device in devices:
            with self.subTest(device=device.name):
                tr=OpenCLDecoderTrainer(device,x,y,w,embedding_grad="indexed")
                for xx,yy in [(x,y),(x[::-1].copy(),y[::-1].copy())]:
                    tr.set_batch(xx,yy)
                    before=tr.weights()
                    expected=gradients(xx,yy,before)
                    tr.step(.1)
                    after=tr.weights()
                    for k in NAMES:
                        np.testing.assert_allclose(tr._read(tr.g[k],tr.shapes[k]),expected[k],rtol=1e-3,atol=1e-5)
                        np.testing.assert_allclose(after[k],before[k]-.1*expected[k],rtol=3e-4,atol=2e-5)
