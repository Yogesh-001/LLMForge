"""First Medic-500M backend milestone: train frozen INT4 linear LoRA adapters."""
import argparse
import gc
import time
import numpy as np

from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_lora import quantize, reference, OpenCLLoRALinear
from llmforge.opencl_optimizer import AdamW


def sample(m,k,n,r):
    rng=np.random.default_rng(42)
    rand=lambda shape:rng.standard_normal(shape,dtype=np.float32)
    x=rand((m,k))*np.float32(.5)
    base=rand((k,n))*np.float32(k**-.5)
    q=quantize(base,64); w=q.dequantize()
    a=rand((k,r))*np.float32(k**-.5); b=np.zeros((r,n),np.float32)
    teacher_a=rand((k,r))*np.float32(k**-.5)
    teacher_b=rand((r,n))*np.float32(.15)
    target=x@w+np.float32(2)*(x@teacher_a)@teacher_b
    rmse=float(np.sqrt(np.mean((base-w)**2)/np.mean(base**2)))
    return x,target,q,w,a,b,rmse


def assert_frozen(tr,q):
    packed=np.empty_like(q.packed); scales=np.empty_like(q.scales)
    tr.cl.enqueue_copy(tr.queue,packed,tr.packed,is_blocking=True)
    tr.cl.enqueue_copy(tr.queue,scales,tr.scales,is_blocking=True)
    np.testing.assert_array_equal(packed,q.packed)
    np.testing.assert_array_equal(scales,q.scales)


def audit(device):
    x,y,q,w,a,b,_=sample(17,65,33,5) # odd shapes, tail groups, multiple tiles
    lr=np.float32(.003); opt=AdamW({"A":a,"B":b})
    tr=OpenCLLoRALinear(device,x,y,q,a,b,alpha=10)
    for _ in range(3):
        expected=reference(x,y,w,a,b,np.float32(2))
        weights=opt.step({"A":a,"B":b},{"A":expected["dA"],"B":expected["dB"]},lr)
        tr.step(lr);tr.finish()
        for name,shape in (("pred",y.shape),("dy",y.shape),("xa",(17,5)),("dx",x.shape)):
            np.testing.assert_allclose(tr._read(tr.work[name],shape),expected[name],
                                       rtol=3e-3,atol=3e-6,err_msg=name)
        for group,values in ((tr.grad,{"A":expected["dA"],"B":expected["dB"]}),
                             (tr.w,weights),(tr.mom1,opt.m),(tr.mom2,opt.v)):
            for name,value in tr.snapshot(group).items():
                np.testing.assert_allclose(value,values[name],rtol=3e-3,atol=3e-6,err_msg=name)
        # Use actual GPU state for the next audit (including Adam moments).
        state=tr.snapshot(tr.w);a,b=state["A"],state["B"]
        opt.m=tr.snapshot(tr.mom1);opt.v=tr.snapshot(tr.mom2)
    assert_frozen(tr,q)
    print("Odd-shape INT4 forward, adapter gradients, input gradient, moment/update and frozen-base audits: PASS")


def test(device,m,k,n,steps):
    rank=8
    x,y,q,w,a,b,rmse=sample(m,k,n,rank)
    tr=OpenCLLoRALinear(device,x,y,q,a,b,alpha=16)
    def loss(a,b): return float(np.mean((reference(x,y,w,a,b,np.float32(2))["pred"]-y)**2))
    before=loss(a,b);lr=np.float32(.003)
    tr.step(lr);tr.finish() # warmup update
    times=[]
    for _ in range(steps):
        begin=time.perf_counter();tr.step(lr);tr.finish()
        times.append((time.perf_counter()-begin)*1000)
    state=tr.snapshot(tr.w);after=loss(state["A"],state["B"])
    if not np.isfinite(after) or after>=before: raise AssertionError("Fixed-batch loss failed to decrease")
    assert_frozen(tr,q)
    # Same-state final audit includes the input gradient through frozen INT4 weights.
    expected=reference(x,y,w,state["A"],state["B"],np.float32(2))
    tr.step(lr);tr.finish()
    np.testing.assert_allclose(tr._read(tr.work["dx"],x.shape),expected["dx"],rtol=4e-3,atol=4e-6)
    for name,g in tr.snapshot(tr.grad).items():
        np.testing.assert_allclose(g,expected["d"+name],rtol=4e-3,atol=4e-6)
    print(f"Linear {k} -> {n} | rows={m} rank={rank} frozen={k*n:,} trainable={(k+n)*rank:,}")
    print(f"FP32 base={k*n*4/1024**2:.3f} MiB | packed base+scales={q.nbytes/1024**2:.3f} MiB"
          f" | compression={k*n*4/q.nbytes:.2f}x")
    print(f"Quantization relative RMSE vs FP32 base={rmse:.5f}")
    print(f"All allocated OpenCL buffers={tr.buffer_bytes/1024**2:.3f} MiB (logical, excludes driver)")
    print(f"Median training step={np.median(times):.3f} ms | MSE={before:.8f} -> {after:.8f}")
    print("Final same-state gradients, input gradient and frozen-base checks: PASS")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=12)
    p.add_argument("--device",default="",help="case-insensitive substring of device name; default all GPUs")
    a=p.parse_args()
    if not 3<=a.steps<=50:p.error("steps 3..50")
    devices=[d for d in gpu_devices() if a.device.lower() in d.name.lower()]
    if not devices:raise SystemExit("No matching OpenCL GPUs")
    print("Uniform symmetric INT4 with FP32 group scales; not NF4 QLoRA.")
    print("Frozen linear layer microbenchmark, not whole-model fine-tuning.")
    for device in devices:
        print("\nGPU:",device.name)
        audit(device);gc.collect()
        for shape in ((128,896,896),(64,896,4864)):
            test(device,*shape,a.steps);gc.collect()


if __name__=="__main__":main()
