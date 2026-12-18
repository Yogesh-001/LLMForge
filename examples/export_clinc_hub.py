"""Package the evaluated frozen AMD checkpoint for Hugging Face Hub; no upload."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
from llmforge import intent_inference
from llmforge.intent_data import classification_metrics,fit_naive_bayes,predict_naive_bayes
from examples.opencl_clinc_evaluate import load_checkpoint
from examples.opencl_clinc_intent import evaluate
from llmforge.opencl_decoder import forward

RELEASE_SHA="4c2e05fd502c01378e2c89476f0dd2bb43238ed5b6abfd059a5f97c700349aa0"


def verify_metrics(record,actual):
    if set(record)!=set(actual):raise ValueError("Metric keys mismatch")
    for key,v in actual.items():
        if not np.isclose(record[key],v,rtol=1e-4,atol=1e-5):raise ValueError(f"Metric mismatch: {key}")


def model_card(config,report,nparams,weight_sha):
    val=report["validation"]; test=report["test"]
    nb=report["baseline_test"]["naive_bayes"]; nbv=config["baseline_validation"]["naive_bayes"]
    return f"""---
language:
- en
pipeline_tag: text-classification
tags:
- numpy
- safetensors
- opencl
- intent-classification
- trained-from-scratch
---
# LLMForge-Intent-45K

Experimental lightweight, closed-set intent router trained from scratch with
the [LLMForge OpenCL backend](https://github.com/Yogesh-001/LLMForge/tree/llmforge-v2).
This is a **single-block, single-head Transformer token classifier**, not a
general-purpose LLM or a complete tool-calling system.

## Model and training

- Parameters: {nparams:,}, FP32, {nparams*4:,} raw tensor bytes.
- Learned token/position embeddings, causal last-position attention,
  RMSNorm, SwiGLU, residual connections and vocabulary projection.
- Device recorded by original checkpoint: {config["device"]} (AMD Radeon R7 M460, 2 GB VRAM for the frozen AMD release).
- Custom OpenCL forward/backward kernels and AdamW updates; no CUDA or PyTorch training.
- Learning rate {config["learning_rate"]:.3g}, weight decay {config["weight_decay"]:.3g},
  batch {config["batch_size"]}, {len(config["history"])} training epochs,
  seed {config["seed"]}, selected epoch {config["best_epoch"]} by validation macro-F1 then loss.
- Vocabulary: {len(config["vocabulary"])} tokens, context {config["context"]}.

## Evaluation

20 alphabetical training intents from CLINC150, official train/validation/test
splits ({config["dataset_stats"]["train"]["examples"]}/{val["examples"]}/{test["examples"]} examples).
The vocabulary was fit to training text only. Cross-split token-identical
examples were excluded; the test was evaluated after the recipe was frozen.
GPU-trained weights are evaluated with the NumPy reference.

| Method | Validation accuracy | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| LLMForge | {val["accuracy"]:.2%} | {test["accuracy"]:.2%} | {test["macro_f1"]:.4f} |
| Naive Bayes | {nbv["accuracy"]:.2%} | {nb["accuracy"]:.2%} | {nb["macro_f1"]:.4f} |
| Majority | {config["baseline_validation"]["majority"]["accuracy"]:.2%} | {report["baseline_test"]["majority"]["accuracy"]:.2%} | {report["baseline_test"]["majority"]["macro_f1"]:.4f} |

The frozen model does **not** outperform Naive Bayes on the independent test.
GPU training is slower than the laptop NumPy baseline for this workload;
the experimental indexed gradient also did not improve performance.
See [benchmark log](https://github.com/Yogesh-001/LLMForge/blob/llmforge-v2/benchmarks/opencl-laptop-baseline.md).

Dataset: [CLINC150](https://archive.ics.uci.edu/dataset/570/clinc150),
UCI, DOI 10.24432/C5MP58, CC BY 4.0. Larson et al. (2019),
[An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/).
This subset is not the full CLINC150 benchmark.

## Local usage

Download this model repository, then install dependencies and run:

```bash
python -m pip install -r requirements.txt
python inference.py "set an alarm for seven" "book a flight to London"
```

Or import the downloaded `inference.py` and use `IntentModel.from_directory(path)`.
Scores are uncalibrated full-vocabulary softmax probabilities; the predicted
label uses unrestricted token argmax (a non-intent token produces a null label).
The top intents are diagnostic, not an out-of-scope rejection mechanism.
No GPU needed for inference. Custom NumPy inference; not compatible with
Transformers AutoModel or a managed inference endpoint out of the box.

## Supported intents

{", ".join(config["labels"])}

## Limitations

English only; closed-set, single-intent routing; no arguments, tool execution,
out-of-scope detection, general text generation or long-context support.
Unseen words map to an unknown token and requests beyond 15 words are truncated.
No reliability claim for high-stakes or production use.

## Reproducibility

- Source NPZ SHA256: `{report["checkpoint_sha256"]}`
- Safetensors SHA256: `{weight_sha}`
- Dataset SHA256: `{report["dataset_sha256"]}`
- Training history and test metrics: `training_config.json`, `test_report.json`.
- Source training commit: `e834348d38387412232d8b2081c8f9dc0f2c3f55`.

Model/code license to be selected by the repository owner before public release.
Dataset attribution above does not itself grant a model/code license.
"""


def export(checkpoint,data,output,expected_sha=RELEASE_SHA):
    from safetensors.numpy import save_file
    cfg,splits,w,digest=load_checkpoint(checkpoint,data)
    if digest!=expected_sha:raise ValueError("Not the frozen release checkpoint")
    report=json.loads((checkpoint/"test_report.json").read_text(encoding="utf-8"))
    if (report["checkpoint_sha256"]!=digest or report["dataset_sha256"]!=cfg["dataset_sha256"]
            or report["optimizer"]!=cfg["optimizer"] or report["seed"]!=cfg["seed"]
            or report["selected_epoch"]!=cfg["best_epoch"]):
        raise ValueError("Test report provenance mismatch")
    ids=cfg["label_ids"]
    val=evaluate(*splits["val"],w,ids)
    verify_metrics(cfg["validation"],val)
    verify_metrics(report["validation"],val)
    verify_metrics(report["test"],evaluate(*splits["test"],w,ids))
    x,y=splits["train"]; xt,yt=splits["test"]
    nb=fit_naive_bayes(x,y,ids,len(cfg["vocabulary"]))
    verify_metrics(report["baseline_test"]["naive_bayes"],classification_metrics(predict_naive_bayes(xt,nb,ids),yt,ids))
    verify_metrics(report["baseline_test"]["majority"],classification_metrics(np.full(len(yt),int(np.bincount(y).argmax())),yt,ids))
    if output.exists():raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest=Path(tmp)/"model";dest.mkdir()
        config={k:cfg[k] for k in ("architecture","vocabulary","labels","label_ids","context","width","ffn_width")}
        (dest/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
        (dest/"training_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
        (dest/"test_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        save_file({k:np.ascontiguousarray(a) for k,a in w.items()},str(dest/"model.safetensors"),metadata={"source_checkpoint_sha256":digest})
        shutil.copyfile(intent_inference.__file__,dest/"inference.py")
        (dest/"requirements.txt").write_text("numpy>=1.24\nsafetensors>=0.4\n",encoding="utf-8")
        model=intent_inference.IntentModel.from_directory(dest)
        for k,a in w.items():np.testing.assert_array_equal(model.weights[k],a)
        # Numerical parity for the full validation split, not just a demo.
        xv=splits["val"][0]
        for i in range(0,len(xv),128):
            batch=xv[i:i+128]
            np.testing.assert_allclose(intent_inference.logits(batch,model.weights),forward(batch,w)[0],rtol=1e-6,atol=1e-6)
        weight_sha=hashlib.sha256((dest/"model.safetensors").read_bytes()).hexdigest()
        (dest/"README.md").write_text(model_card(cfg,report,sum(a.size for a in w.values()),weight_sha),encoding="utf-8")
        dest.rename(output)
    print("Frozen checkpoint/report verified; exact tensor round trip and validation logits: PASS")
    print("Safetensors SHA256:",weight_sha)
    print("Hub-ready local folder:",output)
    print("No network upload performed.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=Path("outputs/clinc-adamw/Iceland"))
    p.add_argument("--data",type=Path,default=Path("outputs/clinc150/data_full.json"))
    p.add_argument("--output",type=Path,default=Path("outputs/hf/LLMForge-Intent-45K"))
    args=p.parse_args()
    export(args.checkpoint,args.data,args.output)


if __name__=="__main__":main()
