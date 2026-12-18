"""One-block decoder: train and test a synthetic next-token tool task."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from examples.opencl_attention_tool import task
from llmforge.opencl_decoder import init_weights, objective, gradients, numpy_step, OpenCLDecoderTrainer, NAMES
from llmforge.opencl_backend import gpu_devices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="")
    p.add_argument("--steps",type=int,default=200)
    p.add_argument("--learning-rate",type=float,default=.1)
    p.add_argument("--cpu-only",action="store_true")
    p.add_argument("--save-dir",type=Path,default=None,help="Optional local checkpoint directory")
    args=p.parse_args()
    if not 1<=args.steps<=1000:p.error("steps outside 1..1000")
    lr=np.float32(args.learning_rate)
    if not np.isfinite(lr) or lr<=0:p.error("invalid learning rate")
    (x,y),(xt,yt),vocab=task()
    initial=init_weights(len(vocab),x.shape[1],24,48)
    print("One-block decoder, synthetic held-out identifier task; shared verbs/templates")
    print(f"Train={len(y)}, held-out={len(yt)}, parameters={sum(a.size for a in initial.values())}")
    initial_metrics=objective(xt,yt,initial)
    print("Initial held-out:",initial_metrics)
    w=initial
    start=time.perf_counter()
    for _ in range(args.steps):w=numpy_step(x,y,w,lr)
    print(f"CPU avg step (ms): {(time.perf_counter()-start)*1000/args.steps:.6f}")
    cpu_metrics=objective(xt,yt,w)
    print("CPU held-out:",cpu_metrics)

    def save(weights,device,metrics):
        if args.save_dir is None:return
        path=args.save_dir/("cpu" if device=="CPU" else "".join(c if c.isalnum() else "_" for c in device))
        path.mkdir(parents=True,exist_ok=True)
        np.savez(path/"weights.npz",**weights)
        (path/"config.json").write_text(json.dumps({"architecture":"one-block-single-head-postnorm",
            "vocabulary":vocab,"context":x.shape[1],"width":24,"ffn_width":48,
            "steps":args.steps,"learning_rate":float(lr),"device":device,"synthetic_held_out":metrics},indent=2))
        print("Local checkpoint:",path)

    if args.cpu_only:
        save(w,"CPU",cpu_metrics)
        return
    devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if not devices:raise SystemExit("No matching GPU")
    failed=False
    for device in devices:
        print("\nGPU:",device.name)
        try:
            tr=OpenCLDecoderTrainer(device,x,y,initial)
            expected=gradients(x,y,initial)
            tr.step(lr)
            for name,actual in tr.weights().items():
                np.testing.assert_allclose(tr._read(tr.g[name],tr.shapes[name]),expected[name],rtol=1e-3,atol=1e-5)
                np.testing.assert_allclose(actual,initial[name]-lr*expected[name],rtol=3e-4,atol=2e-5)
            print("Initial 12 gradient matrices and updates: PASSED")
            tr.reset_weights(initial)
            # Only continuous GPU training is timed; checkpoints are outside it.
            start=time.perf_counter()
            for _ in range(args.steps):tr.step(lr)
            tr.finish()
            print(f"GPU-resident avg step (ms): {(time.perf_counter()-start)*1000/args.steps:.6f}")
            actual=tr.weights()
            metrics=objective(xt,yt,actual)
            print("GPU-trained held-out (NumPy evaluation):",metrics)
            print("Held-out accuracy difference vs CPU:",abs(metrics["accuracy"]-cpu_metrics["accuracy"]))
            print("Held-out loss difference vs CPU:",abs(metrics["loss"]-cpu_metrics["loss"]))
            print("Independent max weight delta vs CPU:",max(float(np.max(np.abs(actual[k]-w[k]))) for k in NAMES))
            expected=gradients(x,y,actual)
            tr.step(lr) # audit one extra step, not saved as the trained model
            for name in NAMES:
                np.testing.assert_allclose(tr._read(tr.g[name],tr.shapes[name]),expected[name],rtol=1e-3,atol=1e-5)
            print("Final-state 12 gradient matrices: PASSED")
            if (not np.isfinite(metrics["loss"]) or metrics["accuracy"] <= initial_metrics["accuracy"]
                    or metrics["loss"] >= initial_metrics["loss"]):
                raise ValueError("Training did not produce a finite improved model")
            save(actual,device.name,metrics)
        except Exception as exc:
            failed=True
            print("FAILED:",exc)
    if failed:raise SystemExit(1)


if __name__=="__main__":main()
