"""Evaluate a frozen inference checkpoint with no training or model selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from examples.opencl_clinc_intent import read_data,evaluate
from llmforge.intent_data import prepare,classification_metrics,fit_naive_bayes,predict_naive_bayes
from llmforge.opencl_decoder import init_weights,NAMES


def load_checkpoint(path,data_path):
    config=json.loads((path/"config.json").read_text(encoding="utf-8"))
    raw,digest=read_data(data_path)
    if digest!=config["dataset_sha256"]:raise ValueError("Dataset SHA256 mismatch")
    if config["architecture"]!="one-block-single-head-postnorm":raise ValueError("Unsupported architecture")
    splits,vocab,labels,stats=prepare(raw)
    label_ids=list(range(3,3+len(labels)))
    if vocab!=config["vocabulary"] or labels!=config["labels"] or label_ids!=config["label_ids"]:
        raise ValueError("Tokenizer or intent mapping mismatch")
    if stats!=config["dataset_stats"]:raise ValueError("Dataset preparation mismatch")
    if config["context"]!=splits["train"][0].shape[1]:raise ValueError("Context mismatch")
    expected=init_weights(len(vocab),config["context"],config["width"],config["ffn_width"])
    weights_file=path/"weights.npz"
    with np.load(weights_file,allow_pickle=False) as archive:
        if set(archive.files)!=set(NAMES):raise ValueError("Checkpoint tensor names mismatch")
        w={k:archive[k] for k in NAMES}
    for k in NAMES:
        if w[k].shape!=expected[k].shape or w[k].dtype!=np.float32 or not np.isfinite(w[k]).all():
            raise ValueError(f"Invalid tensor {k}")
    return config,splits,w,hashlib.sha256(weights_file.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("outputs/clinc150/data_full.json"))
    p.add_argument("--test",action="store_true",help="Score the untouched test split only after freezing the recipe")
    args=p.parse_args()
    config,splits,w,digest=load_checkpoint(args.checkpoint,args.data)
    ids=config["label_ids"]
    val=evaluate(*splits["val"],w,ids)
    for key in ("accuracy","macro_f1","loss","restricted_accuracy"):
        if not np.isclose(val[key],config["validation"][key],rtol=1e-4,atol=1e-5):
            raise ValueError(f"Saved validation metric mismatch: {key}")
    report={"checkpoint_sha256":digest,"dataset_sha256":config["dataset_sha256"],
            "optimizer":config.get("optimizer","sgd"),"seed":config["seed"],
            "selected_epoch":config["best_epoch"],"validation":val}
    print("Checkpoint verified:",digest)
    print("Validation:",val)
    if args.test:
        x,y=splits["train"]; xt,yt=splits["test"]
        nb=fit_naive_bayes(x,y,ids,len(config["vocabulary"]))
        report["test"]=evaluate(xt,yt,w,ids)
        report["baseline_test"]={
            "majority":classification_metrics(np.full(len(yt),int(np.bincount(y).argmax())),yt,ids),
            "naive_bayes":classification_metrics(predict_naive_bayes(xt,nb,ids),yt,ids)}
        print("Frozen checkpoint test:",report["test"])
        print("Test baselines:",report["baseline_test"])
        output=args.checkpoint/"test_report.json"
        output.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("Report:",output)
    else:print("Test stays unscored; use --test only for the frozen release candidate.")


if __name__=="__main__":main()
