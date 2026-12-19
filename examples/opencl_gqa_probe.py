"""Validate Qwen-compatible GQA and RoPE on local GPUs (synthetic projections)."""
import argparse
import gc
import time
import numpy as np
from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_gqa import OpenCLGQA, reference


def run(device,b,t,hq,hk,d,steps):
    import pyopencl as cl
    rng=np.random.default_rng(42)
    qs=(b,t,hq,d); ks=(b,t,hk,d)
    rand=lambda s:rng.standard_normal(s,dtype=np.float32)*np.float32(.5)
    q,k,v,dc=rand(qs),rand(ks),rand(ks),rand(qs)
    ref=reference(q,k,v,dc)
    engine=OpenCLGQA(device,b,t,hq,hk,d)
    mf=cl.mem_flags
    def upload(x):return cl.Buffer(engine.ctx,mf.READ_WRITE|mf.COPY_HOST_PTR,hostbuf=x)
    def alloc(shape):return cl.Buffer(engine.ctx,mf.READ_WRITE,int(np.prod(shape))*4)
    qb,kb,vb,dcb=map(upload,(q,k,v,dc))
    ob,dqb,dkb,dvb=map(alloc,(qs,qs,ks,ks))
    def read(buf,shape):
        out=np.empty(shape,np.float32);cl.enqueue_copy(engine.q,out,buf,is_blocking=True);return out
    def check():
        for name,buf,shape,expected in zip(("context","dQ","dK","dV"),(ob,dqb,dkb,dvb),(qs,qs,ks,ks),ref):
            np.testing.assert_allclose(read(buf,shape),expected,rtol=3e-3,atol=1e-5,err_msg=name)
    def step():
        engine.forward(qb,kb,vb,ob);engine.backward(dcb,dqb,dkb,dvb)
    step();engine.q.finish();check()
    # Future key/value perturbation cannot alter earlier context.
    changed_k=k.copy();changed_v=v.copy();changed_k[:,-1]+=5;changed_v[:,-1]-=5
    cl.enqueue_copy(engine.q,kb,changed_k,is_blocking=True)
    cl.enqueue_copy(engine.q,vb,changed_v,is_blocking=True)
    engine.forward(qb,kb,vb,ob)
    np.testing.assert_allclose(read(ob,qs)[:,:-1],ref[0][:,:-1],rtol=3e-3,atol=1e-5)
    cl.enqueue_copy(engine.q,kb,k,is_blocking=True)
    cl.enqueue_copy(engine.q,vb,v,is_blocking=True)
    times=[]
    for _ in range(steps):
        start=time.perf_counter();step();engine.q.finish();times.append((time.perf_counter()-start)*1000)
    check()
    # q,k,v,dc,out,dq,dk,dv are the caller's I/O buffers.
    io_bytes=4*q.nbytes+4*k.nbytes
    print(f"B={b} T={t} Qheads={hq} KVheads={hk} head_dim={d} theta=1000000")
    print(f"Attention scratch={engine.scratch_bytes/1024**2:.3f} MiB | I/O={io_bytes/1024**2:.3f} MiB")
    print(f"Forward+backward median={np.median(times):.3f} ms")
    print("RoPE + causal context + grouped dQ/dK/dV + future-token isolation: PASS")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context",type=int,default=128)
    parser.add_argument("--steps",type=int,default=5)
    parser.add_argument("--device",default="")
    args=parser.parse_args()
    if not 8<=args.context<=256 or not 3<=args.steps<=20:parser.error("context 8..256; steps 3..20")
    devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if not devices:raise SystemExit("No matching OpenCL GPUs")
    print("Synthetic Q/K/V projections; no Qwen checkpoint loaded or training performed.")
    for device in devices:
        print("\nGPU:",device.name)
        run(device,2,5,4,2,8,args.steps);gc.collect()
        run(device,1,args.context,14,2,64,args.steps);gc.collect()
    print("All GQA tests passed.")


if __name__=="__main__":main()
