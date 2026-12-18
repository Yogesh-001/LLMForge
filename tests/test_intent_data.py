import importlib.util
import unittest
import numpy as np
from llmforge.intent_data import prepare,fit_naive_bayes,predict_naive_bayes,classification_metrics
from llmforge.opencl_decoder import init_weights,gradients,OpenCLDecoderTrainer,NAMES
from llmforge.opencl_backend import gpu_devices


class IntentTests(unittest.TestCase):
    def test_split_and_train_vocab(self):
        raw={"train":[["apple red","a"],["pear green","b"]],
             "val":[["APPLE RED!","b"],["apple novel","a"],["pear novel","b"]],
             "test":[["Apple novel","b"],["apple fresh","a"],["pear fresh","b"]]}
        data,vocab,labels,stats=prepare(raw,classes=2,context=5)
        self.assertEqual(labels,["a","b"])
        self.assertNotIn("novel",vocab)
        self.assertNotIn("fresh",vocab)
        self.assertEqual(stats["val"]["cross_split_removed"],1)
        self.assertEqual(stats["test"]["cross_split_removed"],1)
        self.assertTrue((data["test"][0][:,-1]==2).all())
        self.assertEqual(stats["test"]["unknown_fraction"],.5)
        x,y=data["train"]
        nb=fit_naive_bayes(x,y,[3,4],len(vocab))
        result=classification_metrics(predict_naive_bayes(data["test"][0],nb,[3,4]),data["test"][1],[3,4])
        self.assertEqual(result["accuracy"],1.)
        self.assertEqual(result["macro_f1"],1.)

    def test_replacing_batch_changes_gradients(self):
        if importlib.util.find_spec("pyopencl") is None:self.skipTest("PyOpenCL not installed")
        import pyopencl as cl
        try:devices=gpu_devices()
        except cl.LogicError as e:self.skipTest(str(e))
        if not devices:self.skipTest("No GPU")
        x=np.array([[0,1,2],[3,2,1]],np.int32)
        y=np.array([3,4],np.int32)
        w=init_weights(5,3,4,7)
        for d in devices:
            with self.subTest(device=d.name):
                tr=OpenCLDecoderTrainer(d,x,y,w)
                tr.step(.1)
                x2=x[:,::-1].copy(); x2[0,-1]=3; y2=y[::-1].copy()
                before=tr.weights()
                tr.set_batch(x2,y2)
                ref=gradients(x2,y2,before)
                tr.step(.1)
                after=tr.weights()
                for k in NAMES:
                    np.testing.assert_allclose(after[k],before[k]-.1*ref[k],rtol=3e-4,atol=2e-5)
                with self.assertRaises(ValueError):tr.set_batch(x2[:1],y2[:1])
