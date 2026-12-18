import importlib.util
import unittest
import numpy as np
from llmforge.opencl_optimizer import AdamW
from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_decoder import OpenCLDecoderTrainer,init_weights,gradients,NAMES


class OptimizerTests(unittest.TestCase):
    def test_adamw_scalar_two_steps(self):
        w={"E":np.array([1.,-2.],np.float32),"G1":np.ones(1,np.float32)}
        opt=AdamW(w,weight_decay=.1)
        ref=w["E"].astype(np.float64)
        m=np.zeros(2); v=np.zeros(2)
        for step,g in enumerate(([.3,0.],[-.2,.4]),1):
            grad=np.asarray(g,np.float32)
            m=.9*m+.1*grad
            v=.999*v+.001*grad**2
            ref=ref*(1-.01*.1)-.01*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            w=opt.step(w,{"E":grad,"G1":np.zeros(1,np.float32)},.01)
            np.testing.assert_allclose(w["E"],ref,atol=2e-6,rtol=0)
            np.testing.assert_array_equal(w["G1"],[1.])
        self.assertEqual(opt.t,2)
        with self.assertRaises(ValueError):AdamW(w,-1)

    def test_gpu_adamw_moments_and_updates(self):
        if importlib.util.find_spec("pyopencl") is None:self.skipTest("PyOpenCL not installed")
        import pyopencl as cl
        try:devices=gpu_devices()
        except cl.LogicError as exc:self.skipTest(str(exc))
        if not devices:self.skipTest("No GPU")
        ids=np.array([[0,1,2],[3,2,1],[0,0,4]],np.int32)
        y=np.array([3,4,1],np.int32)
        w=init_weights(5,3,7,11)
        for device in devices:
            with self.subTest(device=device.name):
                tr=OpenCLDecoderTrainer(device,ids,y,w,optimizer="adamw")
                opt=AdamW(w)
                for step in range(4):
                    # Different minibatch each step; compare GPU gradient with
                    # NumPy and optimizer math on exactly the GPU gradient.
                    x=np.roll(ids,step,axis=0); target=np.roll(y,step)
                    tr.set_batch(x,target)
                    before=tr.weights(); g=gradients(x,target,before)
                    tr.step(.003)
                    actual={k:tr._read(tr.g[k],tr.shapes[k]) for k in NAMES}
                    expected=opt.step(before,actual,.003)
                    after=tr.weights()
                    for k in NAMES:
                        np.testing.assert_allclose(actual[k],g[k],rtol=1e-3,atol=1e-5)
                        np.testing.assert_allclose(tr._read(tr.m[k],tr.shapes[k]),opt.m[k],rtol=3e-4,atol=1e-7)
                        np.testing.assert_allclose(tr._read(tr.v2[k],tr.shapes[k]),opt.v[k],rtol=3e-4,atol=1e-9)
                        np.testing.assert_allclose(after[k],expected[k],rtol=3e-4,atol=2e-5)
                self.assertEqual(tr.optimizer_step,4)
                tr.reset_optimizer()
                self.assertEqual(tr.optimizer_step,0)
                for k in NAMES:
                    np.testing.assert_array_equal(tr._read(tr.m[k],tr.shapes[k]),np.zeros_like(w[k]))
                    np.testing.assert_array_equal(tr._read(tr.v2[k],tr.shapes[k]),np.zeros_like(w[k]))
