"""All-position causal LM training capacity probe (one Transformer block).

Fixed synthetic sequences, FP32 AMD-resident AdamW. No padding, one attention
head, untied embeddings, learned positions. Not a final Medic architecture.
"""
import argparse
import gc
import time
import numpy as np
from llmforge.opencl_backend import OpenCLLinearTrainer, gpu_devices
from llmforge.opencl_decoder import DECODER_SOURCE, rms, rms_backward, EPS
from llmforge.opencl_optimizer import (ADAMW_SOURCE, AdamW, BETA1, BETA2,
                                      EPSILON, corrections, decay_for)

CAUSAL = r"""
__kernel void causal_prob(__global const float *q,__global const float *k,
    __global float *p,int t,int d,float scale) {
    int r=get_global_id(0), start=(r/t)*t, pos=r%t;
    float mx=-INFINITY;
    for(int j=0;j<=pos;j++){
        float s=0; for(int i=0;i<d;i++) s+=q[r*d+i]*k[(start+j)*d+i];
        p[r*t+j]=s*scale; mx=fmax(mx,s*scale);
    }
    float sum=0;
    for(int j=0;j<=pos;j++){float s=exp(p[r*t+j]-mx);p[r*t+j]=s;sum+=s;}
    for(int j=0;j<t;j++)p[r*t+j]=j<=pos?p[r*t+j]/sum:0.0f;
}
__kernel void causal_context(__global const float *p,__global const float *v,
    __global float *c,int t,int d){
    int i=get_global_id(0),r=i/d,dim=i%d,start=(r/t)*t,pos=r%t;
    float s=0;for(int j=0;j<=pos;j++)s+=p[r*t+j]*v[(start+j)*d+dim];
    c[i]=s;
}
__kernel void causal_scores_grad(__global const float *p,__global const float *v,
    __global const float *dc,__global float *ds,int t,int d,float scale){
    int r=get_global_id(0),start=(r/t)*t,pos=r%t;
    float mean=0;
    for(int j=0;j<=pos;j++){
        float s=0;for(int i=0;i<d;i++)s+=dc[r*d+i]*v[(start+j)*d+i];
        ds[r*t+j]=s;mean+=p[r*t+j]*s;
    }
    for(int j=0;j<t;j++)ds[r*t+j]=j<=pos?p[r*t+j]*(ds[r*t+j]-mean)*scale:0.0f;
}
__kernel void causal_qkv_grad(__global const float *p,__global const float *ds,
    __global const float *q,__global const float *k,__global const float *dc,
    __global float *dq,__global float *dk,__global float *dv,int t,int d){
    int i=get_global_id(0),r=i/d,dim=i%d,start=(r/t)*t,pos=r%t;
    float a=0,b=0,c=0;
    for(int j=0;j<=pos;j++)a+=ds[r*t+j]*k[(start+j)*d+dim];
    for(int j=pos;j<t;j++){
        int row=start+j;
        b+=ds[row*t+pos]*q[row*d+dim];
        c+=p[row*t+pos]*dc[row*d+dim];
    }
    dq[i]=a;dk[i]=b;dv[i]=c;
}
"""

def initial(v,t,d,f,seed=42):
    rng=np.random.default_rng(seed)
    shapes={"E":(v,d),"P":(t,d),"Q":(d,d),"K":(d,d),"V":(d,d),"O":(d,d),
            "G1":(1,d),"G2":(1,d),"F1":(d,f),"F2":(d,f),"F3":(f,d),"U":(d,v)}
    return {k:np.ones(s,np.float32) if k.startswith("G") else
            rng.standard_normal(s,dtype=np.float32)*np.float32(.05 if k in ("E","P") else s[0]**-.5)
            for k,s in shapes.items()}

def forward(ids,w):
    b,t=ids.shape; d=w["E"].shape[1]; n=b*t
    x=(w["E"][ids]+w["P"]).reshape(n,d)
    q,k,v=( (x@w[name]).reshape(b,t,d) for name in ("Q","K","V"))
    scores=(q@k.transpose(0,2,1))*np.float32(d**-.5)
    scores=np.where(np.tril(np.ones((t,t),bool)),scores,-np.inf)
    p=np.exp(scores-scores.max(-1,keepdims=True)); p/=p.sum(-1,keepdims=True)
    c=(p@v).reshape(n,d); h=c@w["O"]+x
    n1,r1=rms(h,w["G1"])
    gate=n1@w["F1"]; up=n1@w["F2"]; sig=.5*(1+np.tanh(.5*gate))
    ff=gate*sig*up; residual=ff@w["F3"]+n1; n2,r2=rms(residual,w["G2"])
    return n2@w["U"],(x,q,k,v,p,c,h,n1,r1,gate,up,sig,ff,residual,n2,r2)

def loss(ids,labels,w):
    z,_=forward(ids,w); z=z-z.max(1,keepdims=True)
    return float((np.log(np.exp(z).sum(1))-z[np.arange(z.shape[0]),labels.ravel()]).mean())

def gradients(ids,labels,w):
    z,(x,q,k,v,p,c,h,n1,r1,gate,up,sig,ff,residual,n2,r2)=forward(ids,w)
    b,t,d=q.shape; n=b*t
    dz=np.exp(z-z.max(1,keepdims=True)); dz/=dz.sum(1,keepdims=True)
    dz[np.arange(n),labels.ravel()]-=1; dz/=np.float32(n)
    g={"U":n2.T@dz}
    dr,g["G2"]=rms_backward(residual,w["G2"],r2,dz@w["U"].T)
    g["F3"]=ff.T@dr; df=dr@w["F3"].T
    da=df*up*sig*(1+gate*(1-sig)); du=df*gate*sig
    g["F1"]=n1.T@da; g["F2"]=n1.T@du
    dh,g["G1"]=rms_backward(h,w["G1"],r1,da@w["F1"].T+du@w["F2"].T+dr)
    g["O"]=c.T@dh; dc=(dh@w["O"].T).reshape(b,t,d)
    dp=dc@v.transpose(0,2,1)
    ds=p*(dp-(dp*p).sum(-1,keepdims=True))*np.float32(d**-.5)
    dq=(ds@k).reshape(n,d); dk=(ds.transpose(0,2,1)@q).reshape(n,d)
    dv=(p.transpose(0,2,1)@dc).reshape(n,d)
    g["Q"]=x.T@dq; g["K"]=x.T@dk; g["V"]=x.T@dv
    dx=dq@w["Q"].T+dk@w["K"].T+dv@w["V"].T+dh
    g["E"]=np.zeros_like(w["E"]); np.add.at(g["E"],ids.ravel(),dx)
    g["P"]=dx.reshape(b,t,d).sum(0)
    return g

class Trainer:
    _matmul=OpenCLLinearTrainer._matmul
    _read=OpenCLLinearTrainer._read
    finish=OpenCLLinearTrainer.finish
    def __init__(self,device,ids,labels,w):
        import pyopencl as cl
        self.cl=cl; self.tile=16
        if device.max_work_group_size<256 or min(device.max_work_item_sizes[:2])<16 or device.local_mem_size<2048:
            raise ValueError("16x16 tiling unsupported")
        self.b,self.t=ids.shape; self.v,self.d=w["E"].shape; self.f=w["F1"].shape[1]
        self.context=cl.Context([device]); self.queue=cl.CommandQueue(self.context)
        self.program=cl.Program(self.context,DECODER_SOURCE+ADAMW_SOURCE+CAUSAL).build(options=["-DTILE=16"])
        for k in ("gemm","embed","ce_gradient","add_inplace","embedding_gradient","position_gradient",
                  "rms_forward","rms_backward","rms_scale_grad","swiglu","swiglu_gradient",
                  "causal_prob","causal_context","causal_scores_grad","causal_qkv_grad","adamw_update"):
            setattr(self,k,cl.Kernel(self.program,k))
        self.bytes=0; mf=cl.mem_flags
        def upload(a):
            self.bytes+=a.nbytes
            return cl.Buffer(self.context,mf.READ_WRITE|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(a))
        def alloc(size):
            self.bytes+=size*4
            return cl.Buffer(self.context,mf.READ_WRITE,size*4)
        self.ids=upload(ids); self.labels=upload(labels)
        self.shapes={k:a.shape for k,a in w.items()}
        self.w={k:upload(a) for k,a in w.items()}
        self.g={k:alloc(a.size) for k,a in w.items()}
        self.m={k:alloc(a.size) for k,a in w.items()}; self.v2={k:alloc(a.size) for k,a in w.items()}
        for group in (self.m,self.v2):
            for k,a in group.items(): cl.enqueue_fill_buffer(self.queue,a,np.float32(0),0,w[k].nbytes)
        n=self.b*self.t; d=self.d; f=self.f; v=self.v
        sizes={k:n*d for k in ("x","q","k","v","c","h","n1","res","n2","dn2","dr","dn1","tmp","dh","dc","dq","dk","dv","dx")}
        sizes.update({k:n*f for k in ("gate","up","ff","df","da","du")})
        sizes.update({"p":n*self.t,"ds":n*self.t,"r1":n,"r2":n,"z":n*v,"dz":n*v})
        self.a={k:alloc(size) for k,size in sizes.items()}
        # Explicitly touch scratch and gradients once; logical allocations only.
        for k,buf in self.a.items(): cl.enqueue_fill_buffer(self.queue,buf,np.float32(0),0,sizes[k]*4)
        for k,buf in self.g.items(): cl.enqueue_fill_buffer(self.queue,buf,np.float32(0),0,w[k].nbytes)
        self.finish(); self.stepnum=0
    def step(self,lr):
        n=self.b*self.t; d=self.d; t=self.t; f=self.f; v=self.v
        N,D,T,V,B=map(np.int32,(n,d,t,v,self.b))
        a,w,g=self.a,self.w,self.g; mm=self._matmul
        def op(name,size,*args): getattr(self,name)(self.queue,(size,),None,*args)
        op("embed",n*d,self.ids,w["E"],w["P"],a["x"],T,D)
        for k in ("Q","K","V"): mm(a["x"],w[k],a[k.lower()],n,d,d)
        scale=np.float32(d**-.5)
        op("causal_prob",n,a["q"],a["k"],a["p"],T,D,scale)
        op("causal_context",n*d,a["p"],a["v"],a["c"],T,D)
        mm(a["c"],w["O"],a["h"],n,d,d); op("add_inplace",n*d,a["h"],a["x"])
        op("rms_forward",n,a["h"],w["G1"],a["n1"],a["r1"],D,EPS)
        mm(a["n1"],w["F1"],a["gate"],n,f,d); mm(a["n1"],w["F2"],a["up"],n,f,d)
        op("swiglu",n*f,a["gate"],a["up"],a["ff"])
        mm(a["ff"],w["F3"],a["res"],n,d,f); op("add_inplace",n*d,a["res"],a["n1"])
        op("rms_forward",n,a["res"],w["G2"],a["n2"],a["r2"],D,EPS)
        mm(a["n2"],w["U"],a["z"],n,v,d); op("ce_gradient",n,a["z"],self.labels,a["dz"],N,V)
        mm(a["n2"],a["dz"],g["U"],d,v,n,transpose_a=True)
        mm(a["dz"],w["U"],a["dn2"],n,d,v,transpose_b=True)
        op("rms_scale_grad",d,a["res"],a["r2"],a["dn2"],g["G2"],N,D)
        op("rms_backward",n,a["res"],w["G2"],a["r2"],a["dn2"],a["dr"],D)
        mm(a["ff"],a["dr"],g["F3"],f,d,n,transpose_a=True)
        mm(a["dr"],w["F3"],a["df"],n,f,d,transpose_b=True)
        op("swiglu_gradient",n*f,a["gate"],a["up"],a["df"],a["da"],a["du"])
        mm(a["n1"],a["da"],g["F1"],d,f,n,transpose_a=True)
        mm(a["n1"],a["du"],g["F2"],d,f,n,transpose_a=True)
        mm(a["da"],w["F1"],a["dn1"],n,d,f,transpose_b=True)
        mm(a["du"],w["F2"],a["tmp"],n,d,f,transpose_b=True)
        op("add_inplace",n*d,a["dn1"],a["tmp"]); op("add_inplace",n*d,a["dn1"],a["dr"])
        op("rms_scale_grad",d,a["h"],a["r1"],a["dn1"],g["G1"],N,D)
        op("rms_backward",n,a["h"],w["G1"],a["r1"],a["dn1"],a["dh"],D)
        mm(a["c"],a["dh"],g["O"],d,d,n,transpose_a=True)
        mm(a["dh"],w["O"],a["dc"],n,d,d,transpose_b=True)
        op("causal_scores_grad",n,a["p"],a["v"],a["dc"],a["ds"],T,D,scale)
        op("causal_qkv_grad",n*d,a["p"],a["ds"],a["q"],a["k"],a["dc"],
           a["dq"],a["dk"],a["dv"],T,D)
        for i,k in enumerate(("Q","K","V")):
            grad=a["d"+k.lower()]
            mm(a["x"],grad,g[k],d,d,n,transpose_a=True)
            mm(grad,w[k],a["dx"] if i==0 else a["tmp"],n,d,d,transpose_b=True)
            if i: op("add_inplace",n*d,a["dx"],a["tmp"])
        op("add_inplace",n*d,a["dx"],a["dh"])
        op("embedding_gradient",v*d,self.ids,a["dx"],g["E"],N,D)
        op("position_gradient",t*d,a["dx"],g["P"],B,T,D)
        self.stepnum+=1; c1,c2=corrections(self.stepnum)
        for k,shape in self.shapes.items():
            size=int(np.prod(shape))
            op("adamw_update",size,w[k],g[k],self.m[k],self.v2[k],lr,BETA1,BETA2,c1,c2,EPSILON,
               decay_for(k,.01),np.int32(size))
    def snapshot(self,group):
        return {k:self._read(buf,self.shapes[k]) for k,buf in group.items()}

def batches(v,b,t):
    rng=np.random.default_rng(123)
    seq=(rng.integers(0,v,size=(b,1))+np.arange(t+1)[None,:])%v
    return np.ascontiguousarray(seq[:,:-1],np.int32),np.ascontiguousarray(seq[:,1:],np.int32)

def audit(device):
    ids,y=batches(33,2,5); w=initial(33,5,16,24)
    z,_=forward(ids,w)
    changed=ids.copy(); changed[:,-1]=(changed[:,-1]+1)%33
    z2,_=forward(changed,w)
    np.testing.assert_allclose(z.reshape(2,5,33)[:,:-1],z2.reshape(2,5,33)[:,:-1],atol=1e-6)
    tr=Trainer(device,ids,y,w); lr=np.float32(.003); opt=AdamW(w)
    for step in range(3):
        g=gradients(ids,y,w); w_next=opt.step(w,g,lr)
        tr.step(lr); tr.finish()
        np.testing.assert_allclose(tr._read(tr.a["z"],(10,33)),forward(ids,w)[0],rtol=3e-3,atol=5e-5)
        for name,group,expected in (("gradient",tr.g,g),("weight",tr.w,w_next),("m",tr.m,opt.m),("v",tr.v2,opt.v)):
            for k,value in tr.snapshot(group).items():
                np.testing.assert_allclose(value,expected[k],rtol=4e-3,atol=4e-5,err_msg=name+":"+k)
        # Same-state reference for next update, including moments.
        w=tr.snapshot(tr.w); opt.m=tr.snapshot(tr.m); opt.v=tr.snapshot(tr.v2)
    print("Small causal-prefix, full-logit, 12-gradient, moment and update audit: PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=8); p.add_argument("--batch",type=int,default=2)
    p.add_argument("--context",type=int,default=32)
    args=p.parse_args()
    if not 3<=args.steps<=30 or not 1<=args.batch<=4 or not 8<=args.context<=128: p.error("steps 3..30; batch 1..4; context 8..128")
    devices=[d for d in gpu_devices() if "AMD" in d.platform.name.upper()]
    if len(devices)!=1: raise SystemExit("Expected one AMD OpenCL GPU")
    dev=devices[0]; print("GPU:",dev.name); audit(dev); gc.collect()
    for v,d,f in ((1024,256,512),(4096,384,768),(8192,512,1024)):
        ids,y=batches(v,args.batch,args.context); w=initial(v,args.context,d,f)
        tr=Trainer(dev,ids,y,w); n=sum(a.size for a in w.values()); lr=np.float32(.003)
        before=loss(ids,y,w); tr.step(lr); tr.finish() # warmup contributes one update
        times=[]
        for _ in range(args.steps):
            start=time.perf_counter(); tr.step(lr); tr.finish(); times.append(time.perf_counter()-start)
        after=loss(ids,y,tr.snapshot(tr.w))
        if not np.isfinite(after) or after>=before: raise AssertionError("Fixed-batch loss did not decrease")
        rate=ids.size/float(np.median(times))
        print(f"\nParameters={n:,} vocab={v} width={d} FFN={f} tokens/step={ids.size}")
        print(f"Logical OpenCL buffers={tr.bytes/1024**2:.2f} MiB (not driver peak)")
        print(f"Median wall step={np.median(times)*1000:.3f} ms | supervised tokens/s={rate:.1f}")
        print(f"Fixed-batch loss: {before:.6f} -> {after:.6f} | finite and decreased")
        print(f"Illustrative hours for 1M / 10M tokens at this rate: {1e6/rate/3600:.2f} / {1e7/rate/3600:.2f}")
        del tr,w; gc.collect()
    print("All-position causal training probe complete. Synthetic batch; not generalization or sustained speed.")

if __name__=="__main__": main()
