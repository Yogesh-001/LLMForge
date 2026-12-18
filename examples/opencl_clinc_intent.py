"""Train one-block OpenCL decoder on a reproducible CLINC150 subset."""
import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from llmforge.intent_data import prepare,classification_metrics,fit_naive_bayes,predict_naive_bayes
from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_optimizer import AdamW
from llmforge.opencl_decoder import init_weights,forward,gradients,numpy_step,OpenCLDecoderTrainer,NAMES

SOURCE="https://archive.ics.uci.edu/static/public/570/clinc150.zip"


def read_data(path):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        print("Downloading CLINC150 from UCI...",flush=True)
        with urllib.request.urlopen(SOURCE,timeout=60) as r:
            with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                names=[n for n in z.namelist() if n.split("/")[-1]=="data_full.json" and not n.startswith("__MACOSX/")]
                if len(names)!=1:raise ValueError("Expected one data_full.json in dataset archive")
                payload=z.read(names[0])
        json.loads(payload)
        path.write_bytes(payload)
    payload=path.read_bytes()
    return json.loads(payload),hashlib.sha256(payload).hexdigest()


def evaluate(x,y,w,label_ids):
    logits=np.concatenate([forward(x[i:i+128],w)[0] for i in range(0,len(y),128)])
    shifted=logits-logits.max(1,keepdims=True)
    loss=np.mean(np.log(np.exp(shifted).sum(1))-shifted[np.arange(len(y)),y])
    result=classification_metrics(logits.argmax(1),y,label_ids)
    result["loss"]=float(loss)
    result["restricted_accuracy"]=float(np.mean(np.asarray(label_ids)[logits[:,label_ids].argmax(1)]==y))
    if not all(np.isfinite(v) for v in result.values()):raise ValueError("Nonfinite metrics")
    return result


def audit(tr,x,y,lr):
    """Independent gradient check and fresh optimizer arithmetic check."""
    tr.set_batch(x,y)
    before=tr.weights()
    expected=gradients(x,y,before)
    tr.reset_optimizer()
    tr.step(lr)
    after=tr.weights()
    actual={name:tr._read(tr.g[name],tr.shapes[name]) for name in NAMES}
    for name in NAMES:
        np.testing.assert_allclose(actual[name],expected[name],rtol=1e-3,atol=1e-5)
    if tr.optimizer=="adamw":
        ref=AdamW(before,tr.weight_decay)
        target=ref.step(before,actual,lr)
        for name in NAMES:
            np.testing.assert_allclose(tr._read(tr.m[name],tr.shapes[name]),ref.m[name],rtol=3e-4,atol=1e-7)
            np.testing.assert_allclose(tr._read(tr.v2[name],tr.shapes[name]),ref.v[name],rtol=3e-4,atol=1e-9)
    else:
        target={name:before[name]-lr*expected[name] for name in NAMES}
    for name in NAMES:
        np.testing.assert_allclose(after[name],target[name],rtol=3e-4,atol=2e-5)
    tr.reset_weights(before)
    tr.reset_optimizer()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("outputs/clinc150/data_full.json"))
    p.add_argument("--save-dir",type=Path,default=Path("outputs/clinc-intent"))
    p.add_argument("--device",default="Iceland")
    p.add_argument("--cpu-only",action="store_true")
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--batch-size",type=int,default=40)
    p.add_argument("--lr",type=float,default=None)
    p.add_argument("--optimizer",choices=["sgd","adamw"],default="sgd")
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--evaluate-test",action="store_true",help="Only after hyperparameters are frozen")
    args=p.parse_args()
    if args.lr is None:args.lr=.003 if args.optimizer=="adamw" else .1
    if not np.isfinite(np.float32(args.weight_decay)) or args.weight_decay<0:p.error("Invalid weight decay")
    if not 1<=args.epochs<=100 or not 1<=args.batch_size<=256 or not np.isfinite(np.float32(args.lr)) or args.lr<=0:
        p.error("Invalid training settings")
    raw,digest=read_data(args.data)
    data,vocab,labels,stats=prepare(raw)
    (x,y),(xv,yv),(xt,yt)=[data[k] for k in ("train","val","test")]
    if len(y)%args.batch_size:p.error("Batch size must evenly divide training examples")
    label_ids=list(range(3,3+len(labels)))
    initial=init_weights(len(vocab),x.shape[1],32,64,seed=args.seed)
    print("CLINC150 20-intent pilot (alphabetically first 20 training labels, closed set)")
    print("Dataset SHA256:",digest)
    print("Intents:",labels)
    print("Dataset:",json.dumps(stats))
    print("Vocabulary:",len(vocab),"Parameters:",sum(a.size for a in initial.values()))
    majority=int(np.bincount(y).argmax())
    nb=fit_naive_bayes(x,y,label_ids,len(vocab))
    baseline=lambda a,b:{"majority":classification_metrics(np.full(len(b),majority),b,label_ids),
                         "naive_bayes":classification_metrics(predict_naive_bayes(a,nb,label_ids),b,label_ids)}
    initial_val=evaluate(xv,yv,initial,label_ids)
    baseline_val=baseline(xv,yv)
    print("Validation baselines:",baseline_val)
    print("Initial validation:",initial_val)
    tr=None
    device_name="CPU"
    batch=args.batch_size
    lr=np.float32(args.lr)
    cpu_optimizer=AdamW(initial,args.weight_decay) if args.optimizer=="adamw" and args.cpu_only else None
    print("Optimizer:",args.optimizer,"learning rate:",float(lr),"weight decay:",args.weight_decay if args.optimizer=="adamw" else 0)
    if not args.cpu_only:
        devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
        if len(devices)!=1:p.error("Select exactly one matching GPU using --device")
        device_name=devices[0].name
        tr=OpenCLDecoderTrainer(devices[0],x[:batch],y[:batch],initial,optimizer=args.optimizer,weight_decay=args.weight_decay)
        audit(tr,x[:batch],y[:batch],lr)
        print("Initial same-state gradients and updates: PASS")
    rng=np.random.default_rng(args.seed)
    w=initial
    best=None
    best_metrics=None
    history=[]
    for epoch in range(1,args.epochs+1):
        order=rng.permutation(len(y))
        start=time.perf_counter()
        for i in range(0,len(y),batch):
            ix=order[i:i+batch]
            if tr is None:
                if cpu_optimizer is None:w=numpy_step(x[ix],y[ix],w,lr)
                else:w=cpu_optimizer.step(w,gradients(x[ix],y[ix],w),lr)
            else:
                tr.set_batch(x[ix],y[ix])
                tr.step(lr)
        if tr is not None:tr.finish()
        elapsed=time.perf_counter()-start
        if tr is not None:w=tr.weights()
        m=evaluate(xv,yv,w,label_ids)
        history.append({"epoch":epoch,"validation":m,"training_seconds":elapsed,
                        "examples_per_second":len(y)/elapsed})
        print(f"Epoch {epoch:02d} | validation accuracy={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} loss={m['loss']:.4f} | {len(y)/elapsed:.1f} examples/s",flush=True)
        if best_metrics is None or (m["macro_f1"],-m["loss"])>(best_metrics["macro_f1"],-best_metrics["loss"]):
            best={k:a.copy() for k,a in w.items()}
            best_metrics=m
            best_epoch=epoch
    if tr is not None:
        tr.reset_weights(best)
        audit(tr,x[-batch:],y[-batch:],lr)
        print("Selected-checkpoint same-state gradients and updates: PASS")
    report={"architecture":"one-block-single-head-postnorm","source":SOURCE,"dataset_sha256":digest,
            "dataset_stats":stats,"labels":labels,"label_ids":label_ids,"vocabulary":vocab,
            "context":x.shape[1],"width":32,"ffn_width":64,"seed":args.seed,"batch_size":batch,
            "learning_rate":float(lr),"optimizer":args.optimizer,"weight_decay":args.weight_decay if args.optimizer=="adamw" else 0,"device":device_name,"best_epoch":best_epoch,
            "initial_validation":initial_val,"baseline_validation":baseline_val,
            "validation":best_metrics,"history":history}
    print("Selected epoch:",best_epoch,"validation:",best_metrics)
    if args.evaluate_test:
        report["test"]=evaluate(xt,yt,best,label_ids)
        report["baseline_test"]=baseline(xt,yt)
        print("Test:",report["test"],"Test baselines:",report["baseline_test"])
    else:print("Test metrics withheld until --evaluate-test is explicitly requested.")
    path=args.save_dir/("".join(c if c.isalnum() else "_" for c in device_name))
    path.mkdir(parents=True,exist_ok=True)
    np.savez(path/"weights.npz",**best)
    (path/"config.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Checkpoint:",path)


if __name__=="__main__":main()
