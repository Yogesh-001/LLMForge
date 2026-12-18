"""Paired benchmark: old embedding scan versus device-side indexed reduction."""
import argparse
import json
import statistics
import time
from pathlib import Path
import numpy as np
from examples.opencl_clinc_intent import read_data, audit
from llmforge.intent_data import prepare
from llmforge.opencl_decoder import OpenCLDecoderTrainer, init_weights, gradients, NAMES
from llmforge.opencl_optimizer import AdamW
from llmforge.opencl_backend import gpu_devices


def microbench(tr,repeats=30):
    """Profile naive scan vs BOTH indexed stages using exactly the same dx."""
    tr.finish()
    cl=tr.cl
    queue=cl.CommandQueue(tr.context,properties=cl.command_queue_properties.PROFILING_ENABLE)
    b,t,d,v=tr.b,tr.t,tr.d,tr.v
    bt=np.int32(b*t); D=np.int32(d)
    a=tr.buf; g=tr.g["E"]
    times={"scan":[],"indexed":[]}
    def run(mode):
        if mode=="scan":
            events=[tr.embedding_gradient(queue,(v*d,),None,tr.ids,a["dx"],g,bt,D)]
        else:
            events=[tr.token_positions(queue,(v,),None,tr.ids,a["token_positions"],a["token_counts"],bt),
                    tr.indexed_embedding_gradient(queue,(v*d,),None,a["token_positions"],a["token_counts"],a["dx"],g,bt,D)]
        events[-1].wait()
        return sum(e.profile.end-e.profile.start for e in events)/1e6
    run("scan")
    scan=tr._read(g,tr.shapes["E"])
    run("indexed")
    indexed=tr._read(g,tr.shapes["E"])
    np.testing.assert_allclose(indexed,scan,rtol=1e-5,atol=1e-7)
    for i in range(repeats):
        for mode in (("scan","indexed") if i%2==0 else ("indexed","scan")):
            times[mode].append(run(mode))
    return {k:statistics.median(a) for k,a in times.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="Iceland")
    p.add_argument("--data",type=Path,default=Path("outputs/clinc150/data_full.json"))
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--save",type=Path,default=Path("outputs/clinc-kernel-benchmark.json"))
    args=p.parse_args()
    if not 10<=args.steps<=500 or not 2<=args.repeats<=10:p.error("Invalid benchmark size")
    devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if len(devices)!=1:p.error("Select exactly one matching GPU")
    data,digest=read_data(args.data)
    splits,vocab,_,_=prepare(data)
    x,y=splits["train"]
    batch=40; lr=np.float32(.003)
    w=init_weights(len(vocab),x.shape[1],32,64,seed=42)
    rng=np.random.default_rng(42)
    batches=[]
    while len(batches)<args.steps+5:
        order=rng.permutation(len(y))
        batches.extend((x[order[i:i+batch]],y[order[i:i+batch]]) for i in range(0,len(y),batch))
    train={k:OpenCLDecoderTrainer(devices[0],*batches[0],w,optimizer="adamw",embedding_grad=k)
           for k in ("scan","indexed")}
    print("GPU:",devices[0].name,"Parameters:",sum(a.size for a in w.values()),"Batch:",batch)
    for k,tr in train.items():
        audit(tr,*batches[0],lr)
        print(k,"gradient/update audit: PASS")
    # Microbenchmark uses real backprop activation gradients, after one step.
    tr=train["indexed"]
    tr.step(lr)
    kernel=microbench(tr)
    print("Embedding kernel median ms:",kernel,"speedup:",kernel["scan"]/kernel["indexed"])
    times={"scan":[],"indexed":[],"cpu":[]}
    for rep in range(args.repeats):
        order=("scan","indexed","cpu") if rep%2==0 else ("cpu","indexed","scan")
        for mode in order:
            if mode=="cpu":
                ww={k:a.copy() for k,a in w.items()}; optimizer=AdamW(ww)
                for a,b in batches[:5]:ww=optimizer.step(ww,gradients(a,b,ww),lr)
                start=time.perf_counter()
                for a,b in batches[5:5+args.steps]:ww=optimizer.step(ww,gradients(a,b,ww),lr)
                elapsed=time.perf_counter()-start
            else:
                tr=train[mode]
                tr.reset_weights(w);tr.reset_optimizer()
                for a,b in batches[:5]:tr.set_batch(a,b);tr.step(lr)
                tr.finish()
                start=time.perf_counter()
                for a,b in batches[5:5+args.steps]:tr.set_batch(a,b);tr.step(lr)
                tr.finish()
                elapsed=time.perf_counter()-start
            times[mode].append(elapsed*1000/args.steps)
            print(f"Repeat {rep+1} {mode}: {times[mode][-1]:.4f} ms/step",flush=True)
        # Independent training trajectories may differ; don't require parity
        # across CPU and GPU. Re-audit each GPU at its final state.
        for k,tr in train.items():
            audit(tr,*batches[-1],lr)
    medians={k:statistics.median(v) for k,v in times.items()}
    report={"device":devices[0].name,"driver":devices[0].driver_version,
            "dataset_sha256":digest,"steps":args.steps,"repeats":args.repeats,
            "batch":batch,"embedding_kernel_ms":kernel,"step_ms":times,
            "median_step_ms":medians,"indexed_over_scan_speedup":medians["scan"]/medians["indexed"],
            "indexed_over_cpu_speedup":medians["cpu"]/medians["indexed"],
            "indexed_extra_buffer_bytes":4*len(vocab)*(batch*x.shape[1]+1)}
    print("Median step times:",medians)
    print("Indexed vs scan training speedup:",report["indexed_over_scan_speedup"])
    print("Indexed vs CPU training speedup:",report["indexed_over_cpu_speedup"])
    print("All same-state checks: PASS")
    args.save.parent.mkdir(parents=True,exist_ok=True)
    args.save.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Report:",args.save)


if __name__=="__main__":main()
