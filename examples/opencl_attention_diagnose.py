"""Diagnose independent FP32 training trajectory drift without hiding failures.

Run from repo root: python -m examples.opencl_attention_diagnose
Local gradient checks compare against NumPy from the SAME GPU weights.
Independent trajectory differences are reported separately. Untimed: device
snapshots deliberately introduce synchronization/host transfers.
"""
import argparse
import numpy as np
from examples.opencl_attention_tool import task
from llmforge.opencl_attention import (
    NAMES, init_weights, forward, gradients, numpy_step, objective, OpenCLAttentionTrainer
)
from llmforge.opencl_backend import gpu_devices

CHECKPOINTS = (1, 5, 20, 50, 75, 100, 150, 200, 300)


def max_abs(a,b):
    return max(float(np.max(np.abs(a[name]-b[name]))) for name in NAMES)


def cpu_ulp_probe(x,y,xt,yt,initial,lr,steps):
    """Shift each parameter by one floating-point step after first CPU update."""
    rng=np.random.default_rng(1)
    a,b=initial,initial
    for step in range(1,steps+1):
        a=numpy_step(x,y,a,lr)
        b=numpy_step(x,y,b,lr)
        if step==1:
            b={name:np.nextafter(value,np.where(rng.random(value.shape)>.5,
                 np.float32(np.inf),np.float32(-np.inf))) for name,value in b.items()}
        if step in CHECKPOINTS or step==steps:
            print(f"  step {step:3d} CPU vs 1-ULP CPU max weight diff: {max_abs(a,b):.8g}")
    print("  CPU held-out:",objective(xt,yt,a))
    print("  Perturbed CPU held-out:",objective(xt,yt,b))
    return a


def report_close(name,actual,expected,rtol,atol):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        print(f"    {name}: NONFINITE")
        return False
    delta=actual-expected
    max_error=float(np.max(np.abs(delta)))
    relative=float(np.linalg.norm(delta.ravel())/max(float(np.linalg.norm(expected.ravel())),1e-12))
    ok=bool(np.allclose(actual,expected,rtol=rtol,atol=atol))
    if not ok:
        print(f"    {name}: FAIL, max abs={max_error:.8g}, relative L2={relative:.8g}")
    return ok


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="")
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--learning-rate",type=float,default=.4)
    p.add_argument("--cpu-only",action="store_true")
    args=p.parse_args()
    if not 1<=args.steps<=1000:p.error("steps outside 1..1000")
    if not np.isfinite(args.learning_rate) or args.learning_rate<=0:p.error("invalid learning rate")
    (x,y),(xt,yt),vocab=task()
    initial=init_weights(len(vocab),x.shape[1],24,seed=42)
    lr=np.float32(args.learning_rate)
    print(f"Diagnostic, learning rate={lr}, updates={args.steps}; not a benchmark")
    print("Independent CPU FP32 sensitivity experiment:")
    cpu=cpu_ulp_probe(x,y,xt,yt,initial,lr,args.steps)
    cpu_metrics=objective(xt,yt,cpu)
    if args.cpu_only:return
    devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if not devices:raise SystemExit("No matching GPU")
    failures=False
    checkpoints=set(CHECKPOINTS)|{args.steps}
    for device in devices:
        print("\nGPU:",device.name)
        tr=OpenCLAttentionTrainer(device,x,y,initial)
        all_local_ok=True
        for step in range(1,args.steps+1):
            check=step in checkpoints
            if check:
                before=tr.weights()
                expected_logits,_=forward(x,before)
                expected_grad=gradients(x,y,before)
                expected_update=numpy_step(x,y,before,lr)
            tr.step(lr)
            if check:
                after=tr.weights()
                # Inspect GPU results from the exact pre-update state.
                actual_logits=tr._read(tr.buf["z"],(len(x),len(vocab)))
                checks=[report_close("logits",actual_logits,expected_logits,3e-4,3e-5)]
                gradient_errors=[]
                for name in NAMES:
                    actual_grad=tr._read(tr.g[name],tr.shapes[name])
                    gradient_errors.append(float(np.max(np.abs(actual_grad-expected_grad[name]))))
                    checks.append(report_close(f"gradient {name}",actual_grad,expected_grad[name],1e-3,3e-6))
                    checks.append(report_close(f"update {name}",after[name],expected_update[name],3e-4,2e-5))
                passed=all(checks)
                all_local_ok &= passed
                print(f"  step {step:3d}: same-state checks {'PASS' if passed else 'FAIL'}; "
                      f"max gradient absolute error={max(gradient_errors):.8g}")
        final=tr.weights()
        metrics=objective(xt,yt,final)
        trajectory_ok=all(np.allclose(final[name],cpu[name],rtol=3e-3,atol=3e-4) for name in NAMES)
        print("  Same-state checks:", "PASS" if all_local_ok else "FAIL")
        print("  Independent final weight tolerance:", "PASS" if trajectory_ok else "FAIL")
        print(f"  Independent trajectory max weight difference: {max_abs(final,cpu):.8g}")
        print("  GPU-trained held-out (NumPy evaluation):",metrics)
        print(f"  Held-out loss difference vs CPU: {abs(metrics['loss']-cpu_metrics['loss']):.8g}")
        print(f"  Held-out accuracy difference vs CPU: {abs(metrics['accuracy']-cpu_metrics['accuracy']):.8g}")
        if not all_local_ok or not trajectory_ok:failures=True
    if failures:raise SystemExit(1)


if __name__=="__main__":main()
