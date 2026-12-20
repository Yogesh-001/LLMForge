"""Train Medic on verified local patient traces; validation only.

Full generated diagnosis/test/treatment SFT; answer-only CE. Separately report
constrained label selection on held-out validation examples. Test is not scored
or used for training. Small controlled dataset, not production diagnostic proof.
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import time
import numpy as np

from examples.opencl_medic_sft_pilot import StackPilot, stats
from llmforge.opencl_backend import gpu_devices
from llmforge.qwen_checkpoint import Checkpoint

LABELS=("retrieval_miss","retrieval_corruption","conflicting_evidence",
        "context_instruction","no_failure","insufficient_evidence")


def jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():yield json.loads(line)


def load_dataset(folder):
    folder=Path(folder)
    path=folder/"diagnoses.jsonl"
    attempts={r["case_id"]:r for r in jsonl(folder/"attempts.jsonl") if r["split"] in ("train","validation")}
    sets={"train":[],"validation":[]};seen=set();split_by_source={};families=defaultdict(set)
    for r in jsonl(path):
        split=r["split"]
        if split=="test":continue
        if split not in sets:raise ValueError("Unknown split")
        if r["case_id"] in seen:raise ValueError("Duplicate example")
        seen.add(r["case_id"]);source=r["source_case"]
        if split_by_source.setdefault(source,split)!=split:raise ValueError("Source leakage")
        families[split].add(r["family"])
        a=attempts[source]
        if a["split"]!=split or a["status"]!="confirmed" or a["clean"]["choice"]!=a["expected"] or a["faulty"]["choice"]==a["expected"] or a["restoration"]["choice"]!=a["expected"]:
            raise ValueError("Invalid restoration provenance: "+source)
        label=r["output"]["diagnosis"]
        expected=(("no_failure","clean_control") if label=="no_failure" else
                  ("insufficient_evidence","redacted_unknown") if label=="insufficient_evidence" else
                  (a["fault"],"controlled_restoration"))
        if (label,r["verification"])!=expected or label not in LABELS:
            raise ValueError("Invalid diagnosis provenance: "+r["case_id"])
        if not all(isinstance(r["output"].get(k),str) and r["output"][k] for k in ("diagnosis","test","treatment")):
            raise ValueError("Missing answer fields")
        sets[split].append(r)
    if not sets["train"] or not sets["validation"] or families["train"]&families["validation"]:
        raise ValueError("Empty split or overlapping domain families")
    return sets,hashlib.sha256(path.read_bytes()).hexdigest()


def render_prompt(r):
    return ("<|im_start|>user\nYou are an LLM diagnostics assistant. "
            "Use the supplied evidence; do not assume a cause if evidence is missing.\n"
            +r["input"]+"<|im_end|>\n<|im_start|>assistant\n")

def render_answer(r):
    a=r["output"]
    return "Diagnosis: "+a["diagnosis"]+"\nTest: "+a["test"]+"\nTreatment: "+a["treatment"]+"<|im_end|>"

def encode(tok,r):
    prompt=render_prompt(r);start=tok.encode(prompt,add_special_tokens=False).ids
    full=tok.encode(prompt+render_answer(r),add_special_tokens=False).ids
    if full[:len(start)]!=start or len(full)<=len(start):raise ValueError("Prompt/answer token boundary changed")
    return start,full

def diagnosis_mask(tok,r,start,full):
    # Include the diagnosis value (and line break if tokenized together).
    prefix=render_prompt(r)+"Diagnosis:"
    pre=tok.encode(prefix,add_special_tokens=False).ids
    label_text=prefix+" "+r["output"]["diagnosis"]
    end=tok.encode(label_text,add_special_tokens=False).ids
    if full[:len(end)]!=end:
        end=tok.encode(label_text+"\n",add_special_tokens=False).ids
    if full[:len(pre)]!=pre or full[:len(end)]!=end or not len(start)<=len(pre)<len(end)<=len(full):
        raise ValueError("Diagnosis token boundary changed; refuse misaligned supervision")
    mask=np.zeros(len(full)-len(start),dtype=bool)
    mask[len(pre)-len(start):len(end)-len(start)]=True
    return mask

def epoch_indices(rows,rng,balance=False):
    if not balance:return rng.permutation(len(rows)).tolist()
    buckets=defaultdict(list)
    for i,r in enumerate(rows):buckets[r["output"]["diagnosis"]].append(i)
    labels=sorted(buckets);pools={k:[] for k in labels};out=[]
    while len(out)<len(rows):
        for k in rng.permutation(labels):
            if not pools[k]:pools[k]=rng.permutation(buckets[k]).tolist()
            out.append(pools[k].pop())
            if len(out)==len(rows):break
    return out

def pack(start,full,context,pad):
    if len(full)-1>context:raise ValueError("Example too long; loss must not be silently truncated")
    tokens=np.full(context,pad,np.int32);tokens[:len(full)-1]=full[:-1]
    pos=np.arange(len(start)-1,len(full)-1,dtype=np.int32);y=np.asarray(full[len(start):],np.int32)
    return tokens,pos,y

def predict_next(model,ids,pad):
    if len(ids)>model.t:raise ValueError("Decode context exhausted")
    tokens=np.full(model.t,pad,np.int32);tokens[:len(ids)]=ids
    return model.forward_case((tokens,np.array([len(ids)-1],np.int32),np.array([pad],np.int32)))[0]

def choose_label(model,tok,r,pad):
    """Constrained greedy diagnosis label selection, not free-text generation."""
    prefix=render_prompt(r)+"Diagnosis:"
    ids=tok.encode(prefix,add_special_tokens=False).ids
    choices={}
    for label in LABELS:
        full=tok.encode(prefix+" "+label,add_special_tokens=False).ids
        if full[:len(ids)]!=ids or len(full)<=len(ids):raise ValueError("Label token boundary changed")
        choices[label]=tuple(full[len(ids):])
    chosen=[]
    while True:
        compatible={k:v for k,v in choices.items() if v[:len(chosen)]==tuple(chosen)}
        if len(compatible)==1:return next(iter(compatible))
        allowed=sorted({v[len(chosen)] for v in compatible.values() if len(v)>len(chosen)})
        if any(len(v)==len(chosen) for v in compatible.values()) or not allowed:
            raise ValueError("Ambiguous label token prefixes")
        if len(allowed)==1:chosen.append(allowed[0]);continue
        logits=predict_next(model,ids+chosen,pad)
        chosen.append(max(allowed,key=lambda i:float(logits[i])))

def classification_metrics(predictions):
    labels=sorted({r["expected"] for r in predictions})
    confusion=Counter((r["expected"],r["predicted"]) for r in predictions)
    f1s=[]
    for k in labels:
        tp=confusion[(k,k)];fp=sum(v for (a,b),v in confusion.items() if b==k and a!=k)
        fn=sum(v for (a,b),v in confusion.items() if a==k and b!=k)
        f1s.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return {"accuracy":sum(r["expected"]==r["predicted"] for r in predictions)/len(predictions),
            "macro_f1_supported_labels":sum(f1s)/len(f1s),
            "examples":len(predictions),"source_cases":len({r["source_case"] for r in predictions}),
            "supported_labels":labels,"missing_labels":sorted(set(LABELS)-set(labels)),
            "confusion":{"|".join(k):v for k,v in sorted(confusion.items())}}

def evaluate(model,tok,rows,cases,pad,decode=True,masks=None):
    total=np.zeros(3,np.float64);diag=np.zeros(3,np.float64);predictions=[]
    for i,(row,case) in enumerate(zip(rows,cases)):
        logits=model.forward_case(case);total+=stats(logits,case[2])
        if masks is not None:
            m=masks[i];diag+=stats(logits[m],case[2][m])
        if decode:
            pred=choose_label(model,tok,row,pad)
            predictions.append({"case_id":row["case_id"],"source_case":row["source_case"],
                                "expected":row["output"]["diagnosis"],"predicted":pred})
    result={"answer_ce":float(total[0]/total[2]),"teacher_forced_token_accuracy":float(total[1]/total[2]),
            "answer_tokens":int(total[2])}
    if masks is not None:result["diagnosis_token_ce"]=float(diag[0]/diag[2]);result["diagnosis_token_accuracy"]=float(diag[1]/diag[2])
    if decode:result["constrained_diagnosis"]=classification_metrics(predictions)
    return result,predictions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",required=True);p.add_argument("--dataset",required=True)
    p.add_argument("--save-dir",required=True);p.add_argument("--device",default="Iceland")
    p.add_argument("--layers",type=int,default=2);p.add_argument("--rank",type=int,default=8)
    p.add_argument("--epochs",type=int,default=2);p.add_argument("--context",type=int,default=0)
    p.add_argument("--lr",type=float,default=.0002)
    p.add_argument("--skip-label-eval",action="store_true",help="Skip constrained diagnosis selection, only evaluate answer CE")
    p.add_argument("--diagnosis-weight",type=float,default=1.,help="Relative CE weight for diagnosis value tokens")
    p.add_argument("--balance-labels",action="store_true",help="Sample label-balanced rounds with original epoch update budget")
    args=p.parse_args()
    if not 1<=args.diagnosis_weight<=32:p.error("diagnosis-weight must be 1..32")
    if not 1<=args.layers<=4 or not 2<=args.rank<=16 or not 1<=args.epochs<=10 or not 0<args.lr<=.01:
        p.error("layers 1..4; rank 2..16; epochs 1..10; lr >0..0.01")
    out=Path(args.save_dir)
    if out.exists():p.error("save-dir exists; choose a new directory")
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path(args.model_dir)/"tokenizer.json"))
    if not hasattr(tok,"encode"):tok=tok.compile()
    sets,digest=load_dataset(args.dataset)
    encoded={k:[encode(tok,r) for r in rows] for k,rows in sets.items()}
    masks={k:[diagnosis_mask(tok,r,*e) for r,e in zip(sets[k],encoded[k])] for k in sets}
    needed=max(len(full)-1 for rows in encoded.values() for _,full in rows)
    # Extra room for constrained label prefixes is covered by full supervised output.
    context=args.context or ((needed+15)//16)*16
    if not needed<=context<=256:p.error(f"Need {needed} tokens, context max 256; do not truncate")
    ck=Checkpoint(args.model_dir);pad=ck.config["eos_token_id"]
    packed={k:[pack(start,full,context,pad) for start,full in rows] for k,rows in encoded.items()}
    cap=max(len(c[2]) for rows in packed.values() for c in rows)
    devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if len(devices)!=1:raise SystemExit("Select exactly one GPU")
    for split,rows in sets.items():
        print(f"{split}: {len(rows)} records / {len({r['source_case'] for r in rows})} source cases",
              dict(Counter(r["output"]["diagnosis"] for r in rows)))
    print("Test split excluded. Context:",context,"Max supervised tokens:",cap)
    overlap={r["input"] for r in sets["train"]}&{r["input"] for r in sets["validation"]}
    print("Exact train/validation input overlap:",len(overlap),"| diagnosis weight:",args.diagnosis_weight,"| balanced labels:",args.balance_labels)
    if overlap and args.balance_labels:raise ValueError("Use a fresh collection without exact cross-split input overlap")
    model=StackPilot(devices[0],ck,packed["train"][0],args.rank,args.layers,cap)
    params=sum(int(np.prod(s)) for s in model.shapes.values())*args.layers
    print(f"Frozen parameters={model.param_count:,}; trainable={params:,}; logical GPU buffers={model.bytes/1024**2:.2f} MiB")
    out.mkdir(parents=True,exist_ok=False)
    base,base_preds=evaluate(model,tok,sets["validation"],packed["validation"],pad,not args.skip_label_eval,masks["validation"])
    print("BASE VALIDATION:",json.dumps(base),flush=True)
    (out/"base_validation_predictions.json").write_text(json.dumps(base_preds,indent=2),encoding="utf-8")
    rng=np.random.default_rng(42);times=[];history=[];lr=np.float32(args.lr)
    for epoch in range(args.epochs):
        agg=np.zeros(3,np.float64)
        order=epoch_indices(sets["train"],rng,args.balance_labels)
        sampled=Counter(sets["train"][i]["output"]["diagnosis"] for i in order)
        for i in order:
            case=packed["train"][i];start=time.perf_counter()
            logits=model.forward_case(case)
            weights=np.where(masks["train"][i],args.diagnosis_weight,1.).astype(np.float32) if args.diagnosis_weight!=1 else None
            model.backward_case(case,logits,audit=model.stepnum==0,token_weights=weights)
            model.apply_updates(lr,audit=model.stepnum==0)
            times.append(time.perf_counter()-start);s=stats(logits,case[2]);agg+=s
            print(f"Update {model.stepnum}: CE={s[0]/s[2]:.4f} answer_tokens={s[2]} step={times[-1]:.3f}s",flush=True)
        val,_=evaluate(model,tok,sets["validation"],packed["validation"],pad,False,masks["validation"])
        report={"epoch":epoch+1,"train_answer_ce":float(agg[0]/agg[2]),"sampled_labels":dict(sampled),"validation":val}
        print("EPOCH:",json.dumps(report),flush=True);history.append(report)
    final,preds=evaluate(model,tok,sets["validation"],packed["validation"],pad,not args.skip_label_eval,masks["validation"])
    print("FINAL VALIDATION:",json.dumps(final),flush=True)
    state={}
    for i in range(model.count):
        model.select(i)
        state.update({f"layer_{model.start+i}.{k}":v for k,v in model.snapshot(model.weights).items()})
    np.savez(out/"medic_adapters.npz",**state)
    (out/"validation_predictions.json").write_text(json.dumps(preds,indent=2),encoding="utf-8")
    result={"dataset_sha256":digest,"patient_metadata":json.loads((Path(args.dataset)/"metadata.json").read_text(encoding="utf-8")),
            "base_checkpoint":str(args.model_dir),"quantization":"symmetric INT4 group64",
            "rank":args.rank,"alpha":2*args.rank,"layers":list(range(model.start,model.layers)),
            "lr":args.lr,"epochs":args.epochs,"diagnosis_weight":args.diagnosis_weight,"balance_labels":args.balance_labels,"cross_split_exact_input_overlap":len(overlap),"base_validation":base,"final_validation":final,
            "history":history,"median_training_step_seconds":float(np.median(times)),
            "scope":"controlled synthetic patient traces; tiny correlated validation; constrained labels, not free generation or treatment efficacy; test untouched"}
    (out/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("Saved local experimental adapters and report:",out)

if __name__=="__main__":main()
