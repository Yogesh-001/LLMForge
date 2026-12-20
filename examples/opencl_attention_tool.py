"""Train a small attention-only causal decoder on synthetic tool tokens."""
import argparse
import time
import numpy as np
from examples.opencl_tool_token import build_task, CONTEXT
from llmforge.opencl_attention import init_weights, objective, numpy_step, OpenCLAttentionTrainer, NAMES
from llmforge.opencl_backend import gpu_devices


def task():
    (x,y),(xt,yt),vocab=build_task()
    decode=lambda a:a.reshape(len(a),CONTEXT,len(vocab)).argmax(-1).astype(np.int32)
    return (decode(x),y),(decode(xt),yt),vocab


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="")
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--cpu-only",action="store_true")
    args=p.parse_args()
    if not 1<=args.steps<=1000:p.error("steps must be between 1 and 1000")
    (x,y),(xt,yt),vocab=task()
    initial=init_weights(len(vocab),CONTEXT,24,seed=42)
    lr=np.float32(.4)
    print("Attention-only decoder; synthetic task, held-out identifiers, shared verbs/templates")
    print(f"Train={len(y)}, test={len(yt)}, vocab={len(vocab)}, parameters={sum(a.size for a in initial.values())}")
    print("Initial held-out:",objective(xt,yt,initial))
    first=numpy_step(x,y,initial,lr)
    w=initial
    start=time.perf_counter()
    for _ in range(args.steps):w=numpy_step(x,y,w,lr)
    print(f"CPU avg step (ms): {(time.perf_counter()-start)*1000/args.steps:.6f}")
    print("CPU held-out:",objective(xt,yt,w))
    if args.cpu_only:return
    devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if not devices:raise SystemExit("No matching GPU")
    failed=False
    for device in devices:
        print("\nGPU:",device.name)
        try:
            tr=OpenCLAttentionTrainer(device,x,y,initial)
            tr.step(lr)
            for name,a in tr.weights().items():
                np.testing.assert_allclose(a,first[name],rtol=2e-4,atol=2e-5)
            print("First update of all seven parameter matrices vs CPU: PASSED")
            tr.reset_weights(initial)
            start=time.perf_counter()
            for _ in range(args.steps):tr.step(lr)
            tr.finish()
            print(f"GPU-resident avg step (ms): {(time.perf_counter()-start)*1000/args.steps:.6f}")
            actual=tr.weights()
            for name in NAMES:
                np.testing.assert_allclose(actual[name],w[name],rtol=3e-3,atol=3e-4)
            print("Final weights vs CPU: PASSED")
            print("GPU-trained held-out (NumPy evaluation):",objective(xt,yt,actual))
        except Exception as exc:
            failed=True
            print("FAILED:",exc)
    if failed:raise SystemExit(1)


if __name__=="__main__":main()
