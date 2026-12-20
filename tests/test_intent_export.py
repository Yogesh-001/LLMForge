import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from examples.export_clinc_hub import export
from examples.opencl_clinc_intent import evaluate
from llmforge.intent_data import prepare,classification_metrics,fit_naive_bayes,predict_naive_bayes
from llmforge.intent_inference import IntentModel,tokenize,logits
from llmforge.opencl_decoder import init_weights,forward


class ExportTests(unittest.TestCase):
    def fixture(self):
        labels=[f"intent_{i:02d}" for i in range(20)]
        raw={s:[[f"{s} word{i} variant{j}",label] for i,label in enumerate(labels) for j in range(2)]
             for s in ("train","val","test")}
        data,vocab,labels,stats=prepare(raw)
        config={"architecture":"one-block-single-head-postnorm","vocabulary":vocab,"labels":labels,
                "label_ids":list(range(3,23)),"context":16,"width":32,"ffn_width":64,
                "dataset_stats":stats,"device":"fixture","optimizer":"adamw","seed":42,"best_epoch":1,
                "batch_size":40,"learning_rate":.003,"weight_decay":.01,"history":[{"epoch":1}]}
        return raw,data,config,init_weights(len(vocab),16,32,64)

    def test_numpy_parity(self):
        raw,data,cfg,w=self.fixture()
        encoded=tokenize([s for s,_ in raw["val"]],cfg)
        np.testing.assert_array_equal(encoded,data["val"][0])
        np.testing.assert_allclose(logits(encoded,w),forward(encoded,w)[0],rtol=1e-6,atol=1e-6)
        self.assertIn("score",IntentModel(cfg,w).predict("an unknown request"))

    @unittest.skipUnless(importlib.util.find_spec("safetensors"),"safetensors not installed")
    def test_export_round_trip_and_hash_rejection(self):
        raw,data,cfg,w=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); checkpoint=root/"checkpoint";checkpoint.mkdir()
            dataset=root/"data.json";dataset.write_text(json.dumps(raw))
            cfg["dataset_sha256"]=hashlib.sha256(dataset.read_bytes()).hexdigest()
            ids=cfg["label_ids"];x,y=data["train"]
            nb=fit_naive_bayes(x,y,ids,len(cfg["vocabulary"]))
            def baseline(xx,yy):
                return {"majority":classification_metrics(np.full(len(yy),int(np.bincount(y).argmax())),yy,ids),
                        "naive_bayes":classification_metrics(predict_naive_bayes(xx,nb,ids),yy,ids)}
            cfg["validation"]=evaluate(*data["val"],w,ids)
            cfg["baseline_validation"]=baseline(*data["val"])
            (checkpoint/"config.json").write_text(json.dumps(cfg))
            np.savez(checkpoint/"weights.npz",**w)
            digest=hashlib.sha256((checkpoint/"weights.npz").read_bytes()).hexdigest()
            report={"checkpoint_sha256":digest,"dataset_sha256":cfg["dataset_sha256"],
                    "optimizer":"adamw","seed":42,"selected_epoch":1,"validation":cfg["validation"],
                    "test":evaluate(*data["test"],w,ids),"baseline_test":baseline(*data["test"])}
            (checkpoint/"test_report.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):export(checkpoint,dataset,root/"wrong","0"*64)
            export(checkpoint,dataset,root/"release",digest)
            model=IntentModel.from_directory(root/"release")
            for k,a in w.items():np.testing.assert_array_equal(model.weights[k],a)
            self.assertTrue((root/"release"/"README.md").exists())
            self.assertTrue((root/"release"/"inference.py").exists())
