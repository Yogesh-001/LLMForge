"""Real Qwen checkpoint LoRA training proof: all seven projections in last block.

Full model runs quantized, first 23 blocks are frozen and cached for a single
prompt. Exact full-vocabulary next-token cross entropy, FP32 rank-r adapters.
Synthetic one-token supervision; no generalization claim or checkpoint upload.
"""
import argparse
from pathlib import Path
import time
import numpy as np

from examples.opencl_qwen_forward import QwenForward
from llmforge.qwen_checkpoint import Checkpoint, rows_of
from llmforge.opencl_backend import OpenCLLinearTrainer, gpu_devices
from llmforge.opencl_decoder import DECODER_SOURCE, rms, rms_backward
from llmforge.opencl_gqa import reference as gqa
from llmforge.opencl_optimizer import AdamW, BETA1, BETA2, EPSILON, corrections

EXTRA=r"""
__kernel void copy_vec(__global const float *a,__global float *b){
    int i=get_global_id(0);b[i]=a[i];
}
__kernel void scatter_last(__global const float *last,__global float *all,int t,int d){
    int i=get_global_id(0);all[i]=i/d==t-1?last[i%d]:0.0f;
}
__kernel void scale_vec(__global float *a,float s){
    int i=get_global_id(0);a[i]*=s;
}
"""


def softmax_loss(logits,label):
    shifted=logits-logits.max();ex=np.exp(shifted)
    return float(np.log(ex.sum())-shifted[label])


def cpu_grad(model,prefix,weights,label):
    """Full CPU reference for the last block and streamed tied vocabulary head."""
    w=model.blocks[-1]["host"];scale=model.scale
    grads={}
    def project(name,x):
        a,b=weights[name+".A"],weights[name+".B"]
        return x@w[name].dequantize().T+scale*((x@a)@b)
    def back(name,x,dy):
        a,b=weights[name+".A"],weights[name+".B"];dh=dy@b.T
        grads[name+".A"]=scale*(x.T@dh);grads[name+".B"]=scale*((x@a).T@dy)
        return dy@w[name].dequantize()+scale*(dh@a.T)
    n1,r1=rms_with_eps(prefix,w["norm1"],model.eps)
    q=(project("q",n1)+w["qb"]).reshape(1,model.t,model.hq,model.dh)
    k=(project("k",n1)+w["kb"]).reshape(1,model.t,model.hk,model.dh)
    v=(project("v",n1)+w["vb"]).reshape(k.shape)
    att=gqa(q,k,v,theta=model.theta).reshape(prefix.shape)
    h=prefix+project("o",att)
    n2,r2=rms_with_eps(h,w["norm2"],model.eps)
    gate=project("gate",n2);up=project("up",n2);sig=np.float32(.5)*(1+np.tanh(np.float32(.5)*gate))
    ff=gate*sig*up;out=h+project("down",ff)
    normalized,rf=rms_with_eps(out,model.final_host,model.eps);last=normalized[-1]
    logits=np.empty(model.v,dtype=prefix.dtype)
    for start in range(0,model.v,2048):
        stop=min(start+2048,model.v);emb=rows_of(model.embedding_host,np.arange(start,stop))
        logits[start:stop]=emb@last
    dz=np.exp(logits-logits.max());dz/=dz.sum();dz[label]-=1
    dlast=np.zeros(model.d,dtype=prefix.dtype)
    for start in range(0,model.v,2048):
        stop=min(start+2048,model.v);emb=rows_of(model.embedding_host,np.arange(start,stop))
        dlast+=dz[start:stop]@emb
    dn=np.zeros_like(out);dn[-1]=dlast
    dout,_=rms_backward(out,model.final_host,rf,dn)
    dff=back("down",ff,dout)
    dgate=dff*up*sig*(1+gate*(1-sig));dup=dff*gate*sig
    dn2=back("gate",n2,dgate)+back("up",n2,dup)
    dh,_=rms_backward(h,w["norm2"],r2,dn2);dh+=dout
    datt=back("o",att,dh)
    _,dq,dk,dv=gqa(q,k,v,datt.reshape(q.shape),theta=model.theta)
    back("q",n1,dq.reshape(model.t,model.d))
    back("k",n1,dk.reshape(model.t,model.kvd))
    back("v",n1,dv.reshape(model.t,model.kvd))
    return logits,grads


def rms_with_eps(x,g,eps):
    r=np.float32(1)/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(eps))
    return x*r*g,r


class LastBlock(QwenForward):
    _matmul=OpenCLLinearTrainer._matmul

    def __init__(self,device,checkpoint,tokens,label,rank=8):
        super().__init__(device,checkpoint,tokens)
        self.rank=rank;self.scale=np.float32(2);self.tile=16;self.stepnum=0;self.label=int(label)
        cl=self.cl
        self.train_program=cl.Program(self.ctx,DECODER_SOURCE+EXTRA).build(options=["-DTILE=16"])
        self.ops={name:cl.Kernel(self.train_program,name) for name in
                  ("gemm","copy_vec","scatter_last","scale_vec","rms_forward","rms_backward","swiglu_gradient","ce_gradient")}
        self.gemm=self.ops["gemm"]
        self.adam=cl.Kernel(self.program,"adamw_update")
        self.target=self.upload(np.array([label],np.int32))
        t,d,f,kv=self.t,self.d,self.f,self.kvd
        self.prefix=self.alloc(t*d)
        self.p={k:self.alloc(n) for k,n in {
            "n1":t*d,"r1":t,"q":t*d,"k":t*kv,"v":t*kv,"att":t*d,"h":t*d,
            "n2":t*d,"r2":t,"gate":t*f,"up":t*f,"ff":t*f,"out":t*d,"fin":t*d,
            "rf":t,"last":d,"logits":self.v,"dy":self.v,"dlast":d,"dfin":t*d,
            "do":t*d,"dff":t*f,"dg":t*f,"du":t*f,"dn2":t*d,"tmp":t*d,"dh":t*d,
            "datt":t*d,"dq":t*d,"dk":t*kv,"dv":t*kv}.items()}
        self.ad={};self.weights={};self.grads={};self.m={};self.v2={};self.shapes={}
        rng=np.random.default_rng(42)
        for name,ins,outs in (("q",d,d),("k",d,kv),("v",d,kv),("o",d,d),
                               ("gate",d,f),("up",d,f),("down",f,d)):
            self.ad[name]={"ins":ins,"outs":outs,"xa":self.alloc(t*rank),
                           "delta":self.alloc(t*outs),"dh":self.alloc(t*rank),
                           "dxextra":self.alloc(t*ins)}
            for suffix,shape in (("A",(ins,rank)),("B",(rank,outs))):
                key=name+"."+suffix;size=int(np.prod(shape));self.shapes[key]=shape
                self.weights[key]=self.alloc(size);self.grads[key]=self.alloc(size)
                self.m[key]=self.alloc(size);self.v2[key]=self.alloc(size)
                value=rng.standard_normal(shape,dtype=np.float32)*np.float32(ins**-.5) if suffix=="A" else np.zeros(shape,np.float32)
                cl.enqueue_copy(self.queue,self.weights[key],value,is_blocking=True)
                for buf in (self.m[key],self.v2[key]):cl.enqueue_fill_buffer(self.queue,buf,np.float32(0),0,size*4)
        self.queue.finish()
        # Cache frozen prefix once; valid only for fixed prompt and frozen first layers.
        self.op("quant_embed",t*d,self.ids,*self.embedding,self.work["x"],np.int32(d),np.int32(64))
        for block in self.blocks[:-1]:self.layer(block)
        self.top("copy_vec",t*d,self.work["x"],self.prefix)
        self.queue.finish()

    def top(self,name,count,*args):
        self.ops[name](self.queue,(count,),None,*args)

    def base_dx(self,dy,base,dx,rows,ins,outs):
        pad=lambda v:((v+15)//16)*16
        # Stored base is [out,in], so input gradient uses it without transpose.
        self.kernel["qgemm"](self.queue,(pad(ins),pad(rows)),(16,16),dy,*base,dx,
                             *map(np.int32,(rows,ins,outs,0,64)))

    def project(self,name,x,out):
        a=self.ad[name];ins,outs,r,t=a["ins"],a["outs"],self.rank,self.t
        self.mm(x,self.blocks[-1][name],out,t,outs,ins)
        self._matmul(x,self.weights[name+".A"],a["xa"],t,r,ins)
        self._matmul(a["xa"],self.weights[name+".B"],a["delta"],t,outs,r)
        self.op("axpy",t*outs,out,a["delta"],self.scale,np.int32(t*outs))

    def project_back(self,name,x,dy,dx=None):
        a=self.ad[name];ins,outs,r,t=a["ins"],a["outs"],self.rank,self.t
        mm=self._matmul;ga,gb=self.grads[name+".A"],self.grads[name+".B"]
        mm(a["xa"],dy,gb,r,outs,t,transpose_a=True)
        mm(dy,self.weights[name+".B"],a["dh"],t,r,outs,transpose_b=True)
        mm(x,a["dh"],ga,ins,r,t,transpose_a=True)
        self.top("scale_vec",ins*r,ga,self.scale);self.top("scale_vec",r*outs,gb,self.scale)
        if dx is not None:
            self.base_dx(dy,self.blocks[-1][name],dx,t,ins,outs)
            mm(a["dh"],self.weights[name+".A"],a["dxextra"],t,ins,r,transpose_b=True)
            self.op("axpy",t*ins,dx,a["dxextra"],self.scale,np.int32(t*ins))

    def train_forward(self):
        p=self.p;b=self.blocks[-1];t,d,f,kv=self.t,self.d,self.f,self.kvd
        D=np.int32(d);eps=np.float32(self.eps)
        self.top("rms_forward",t,self.prefix,b["norm1"],p["n1"],p["r1"],D,eps)
        for name,n in (("q",d),("k",kv),("v",kv)):
            self.project(name,p["n1"],p[name]);self.op("qwen_bias",t*n,p[name],b[name+"b"],np.int32(n))
        self.engine.forward(p["q"],p["k"],p["v"],p["att"])
        self.project("o",p["att"],p["h"]);self.op("axpy",t*d,p["h"],self.prefix,np.float32(1),np.int32(t*d))
        self.top("rms_forward",t,p["h"],b["norm2"],p["n2"],p["r2"],D,eps)
        self.project("gate",p["n2"],p["gate"]);self.project("up",p["n2"],p["up"])
        self.op("qwen_swiglu",t*f,p["gate"],p["up"],p["ff"])
        self.project("down",p["ff"],p["out"]);self.op("axpy",t*d,p["out"],p["h"],np.float32(1),np.int32(t*d))
        self.top("rms_forward",t,p["out"],self.final_norm,p["fin"],p["rf"],D,eps)
        self.op("qwen_last",d,p["fin"],p["last"],np.int32((t-1)*d))
        self.mm(p["last"],self.embedding,p["logits"],1,self.v,d)

    def backward(self):
        p=self.p;b=self.blocks[-1];t,d,f=self.t,self.d,self.f;D=np.int32(d)
        self.top("ce_gradient",1,p["logits"],self.target,p["dy"],np.int32(1),np.int32(self.v))
        self.base_dx(p["dy"],self.embedding,p["dlast"],1,d,self.v)
        self.top("scatter_last",t*d,p["dlast"],p["dfin"],np.int32(t),D)
        self.top("rms_backward",t,p["out"],self.final_norm,p["rf"],p["dfin"],p["do"],D)
        self.project_back("down",p["ff"],p["do"],p["dff"])
        self.top("swiglu_gradient",t*f,p["gate"],p["up"],p["dff"],p["dg"],p["du"])
        self.project_back("gate",p["n2"],p["dg"],p["dn2"])
        self.project_back("up",p["n2"],p["du"],p["tmp"])
        self.op("axpy",t*d,p["dn2"],p["tmp"],np.float32(1),np.int32(t*d))
        self.top("rms_backward",t,p["h"],b["norm2"],p["r2"],p["dn2"],p["dh"],D)
        self.op("axpy",t*d,p["dh"],p["do"],np.float32(1),np.int32(t*d))
        self.project_back("o",p["att"],p["dh"],p["datt"])
        self.engine.backward(p["datt"],p["dq"],p["dk"],p["dv"])
        # Prefix/norm1 are frozen: no input gradient is needed below this block.
        for name in ("q","k","v"):self.project_back(name,p["n1"],p["d"+name])

    def update(self,lr):
        self.stepnum+=1;c1,c2=corrections(self.stepnum)
        for k,shape in self.shapes.items():
            n=int(np.prod(shape))
            self.adam(self.queue,(n,),None,self.weights[k],self.grads[k],self.m[k],self.v2[k],
                      lr,BETA1,BETA2,c1,c2,EPSILON,np.float32(.01),np.int32(n))

    def snapshot(self,group):return {k:self.read(buf,self.shapes[k]) for k,buf in group.items()}

    def audit_step(self,lr):
        prefix=self.read(self.prefix,(self.t,self.d))
        weights=self.snapshot(self.weights)
        expected_logits,expected_grad=cpu_grad(self,prefix,weights,self.label)
        self.train_forward();self.backward();self.queue.finish()
        actual_logits=self.read(self.p["logits"],(self.v,))
        np.testing.assert_allclose(actual_logits,expected_logits,rtol=5e-3,atol=6e-3)
        actual_grad=self.snapshot(self.grads);errors=[]
        for k,g in actual_grad.items():
            exp=expected_grad[k]
            err=float(np.linalg.norm(g-exp)/(np.linalg.norm(exp)+1e-8))
            if not np.isfinite(err) or (err>0.015 and np.max(np.abs(g-exp))>1e-5):
                raise AssertionError(f"{k} relative gradient L2 error {err}")
            errors.append(err)
        # Isolate optimizer parity using the exact GPU-produced gradients.
        opt=AdamW(weights);opt.t=self.stepnum;opt.m=self.snapshot(self.m);opt.v=self.snapshot(self.v2)
        updated=opt.step(weights,actual_grad,lr)
        self.update(lr);self.queue.finish()
        for group,expected in ((self.weights,updated),(self.m,opt.m),(self.v2,opt.v)):
            for k,g in self.snapshot(group).items():
                np.testing.assert_allclose(g,expected[k],rtol=3e-3,atol=2e-6,err_msg=k)
        print(f"Full vocabulary + 14 adapter gradients + moments/updates: PASS | max relative gradient L2={max(errors):.3g}")
        return softmax_loss(actual_logits,self.label)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",required=True);p.add_argument("--device",default="Iceland")
    p.add_argument("--steps",type=int,default=8);p.add_argument("--rank",type=int,default=8)
    p.add_argument("--text",default="A synthetic diagnostic code for the missing evidence case is")
    p.add_argument("--target",default=" amber")
    a=p.parse_args()
    if not 2<=a.steps<=30 or not 2<=a.rank<=16:p.error("steps 2..30; rank 2..16")
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path(a.model_dir)/"tokenizer.json"))
    if not hasattr(tok,"encode"):tok=tok.compile()
    ids=tok.encode(a.text,add_special_tokens=False).ids
    full=tok.encode(a.text+a.target,add_special_tokens=False).ids
    if len(full)!=len(ids)+1 or full[:-1]!=ids:
        raise SystemExit("Target must be one additional token; change --target or --text")
    label=full[-1];devices=[d for d in gpu_devices() if a.device.lower() in d.name.lower()]
    if len(devices)!=1:raise SystemExit("Select one GPU")
    print(f"GPU={devices[0].name}, tokens={len(ids)}, target={label} {tok.decode([label])!r}")
    model=LastBlock(devices[0],Checkpoint(a.model_dir),ids,label,a.rank)
    params=sum(int(np.prod(s)) for s in model.shapes.values());lr=np.float32(.001)
    print(f"Frozen base parameters={model.param_count:,}; trainable adapters={params:,}; final block only")
    print(f"Logical GPU buffers={model.bytes/1024**2:.2f} MiB; fixed frozen-prefix cache")
    model.train_forward();initial=model.read(model.p["logits"],(model.v,))
    # Zero-init B must reproduce the original quantized inference path.
    ordinary=model.forward()
    np.testing.assert_allclose(initial,ordinary,rtol=4e-3,atol=4e-3)
    print("Zero-adapter equality with base forward: PASS")
    before=softmax_loss(initial,label);print(f"Initial target CE={before:.6f}, top={tok.decode([int(initial.argmax())])!r}")
    model.audit_step(lr)
    times=[]
    for i in range(a.steps):
        start=time.perf_counter();model.train_forward();model.backward();model.update(lr);model.queue.finish()
        times.append(time.perf_counter()-start)
        if i==0 or (i+1)%2==0:
            logits=model.read(model.p["logits"],(model.v,))
            print(f"Update {model.stepnum} | pre-update CE={softmax_loss(logits,label):.6f} | {times[-1]:.3f} s",flush=True)
    model.audit_step(lr)
    model.train_forward();final=model.read(model.p["logits"],(model.v,))
    after=softmax_loss(final,label)
    if not np.isfinite(after) or after>=before:raise AssertionError("Fixed-example loss did not decrease")
    print(f"Target loss {before:.6f} -> {after:.6f}; top={tok.decode([int(final.argmax())])!r}")
    print(f"Median cached-prefix training step={np.median(times):.3f} s")
    print("All checks passed. Single synthetic next-token memorization; no held-out task performance.")

if __name__=="__main__":main()
