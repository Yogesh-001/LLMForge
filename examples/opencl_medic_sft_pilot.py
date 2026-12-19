"""Multi-block, answer-only Qwen LoRA SFT on small synthetic fixtures.

Fixed right-padded context; variable prompt/answer lengths, dense causal mask.
Train only last N blocks, recompute their activations for reverse propagation.
Use full vocabulary cross entropy only at answer positions, not prompt/padding.
This is a plumbing pilot, not a competitive diagnostic benchmark.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from examples.opencl_qwen_lora_train import LastBlock, rms_with_eps
from llmforge.qwen_checkpoint import Checkpoint, rows_of
from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_decoder import rms_backward
from llmforge.opencl_gqa import reference as gqa
from llmforge.opencl_optimizer import AdamW,BETA1,BETA2,EPSILON,corrections

EXTRA=r"""

#define CE_WG 128
__kernel void ce_gradient_parallel(__global const float *z,
    __global const int *labels,__global float *dz,int rows,int cols) {
    int r=get_group_id(0),lane=get_local_id(0),base=r*cols;
    __local float work[CE_WG];
    float mx=-INFINITY;
    for(int c=lane;c<cols;c+=CE_WG) mx=fmax(mx,z[base+c]);
    work[lane]=mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int stride=CE_WG/2;stride>0;stride/=2){
        if(lane<stride)work[lane]=fmax(work[lane],work[lane+stride]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    mx=work[0];
    // Every lane must read max before work[] is reused for the sum.
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum=0.0f, correction=0.0f;
    for(int c=lane;c<cols;c+=CE_WG){
        float y=exp(z[base+c]-mx)-correction;
        float next=sum+y;
        correction=(next-sum)-y;
        sum=next;
    }
    work[lane]=sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int stride=CE_WG/2;stride>0;stride/=2){
        if(lane<stride)work[lane]+=work[lane+stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv=1.0f/work[0];
    for(int c=lane;c<cols;c+=CE_WG){
        float prob=exp(z[base+c]-mx)*inv;
        dz[base+c]=(prob-(c==labels[r]?1.0f:0.0f))/(float)rows;
    }
}
__kernel void weight_ce_rows(__global float *g,__global const float *w,int cols){
    int i=get_global_id(0);g[i]*=w[i/cols];
}
__kernel void gather_answers(__global const float *x,__global const int *pos,
    __global float *y,int d){
    int i=get_global_id(0);y[i]=x[pos[i/d]*d+i%d];
}
__kernel void scatter_answers(__global const float *y,__global const int *pos,
    __global float *x,int d,int count){
    int i=get_global_id(0),row=i/d,z=i%d;float s=0;
    for(int j=0;j<count;j++)if(pos[j]==row)s+=y[j*d+z];
    x[i]=s;
}
"""

# Deliberately tiny hand-authored fixtures; observed symptoms, not causal proof.
TRAIN=[
 ("Asked for shipping cost. Retrieved passages only discuss returns; the verified shipping page was absent.","Diagnosis: retrieval miss. Test: retrieve the shipping page."),
 ("Asked for the warranty period. Search returned unrelated login instructions; the warranty document was not retrieved.","Diagnosis: retrieval miss. Test: retrieve the warranty document."),
 ("Retrieved evidence says delivery takes three days. LLM says seven, with no conflicting passages.","Diagnosis: context-use failure. Test: isolate the correct evidence."),
 ("Retrieved paragraph says the fee is zero. LLM claims a fee of ten with no conflicting evidence.","Diagnosis: context-use failure. Test: isolate the correct evidence."),
 ("Response ends mid-sentence. API reports finish_reason=length and the maximum output token budget was reached.","Diagnosis: truncation. Test: increase the output token budget."),
 ("A JSON answer ends before the closing brace. The generation stopped because the output token limit was reached.","Diagnosis: truncation. Test: increase the output token budget."),
 ("LLM gives a wrong number; neither the retrieved passages nor the prompt is available.","Diagnosis: insufficient evidence. Test: inspect prompt and retrieval logs."),
 ("Answer is disputed. No model input, configuration or retrieved documents were recorded.","Diagnosis: insufficient evidence. Test: inspect prompt and retrieval logs."),
]
VALID=[
 ("Asked about office hours. Retrieved documents describe product colors; the verified hours document is missing from retrieval.","Diagnosis: retrieval miss. Test: retrieve the hours document."),
 ("Evidence states the event begins at noon. LLM answers midnight; no contradictory passage is present.","Diagnosis: context-use failure. Test: isolate the correct evidence."),
 ("An explanation cuts off abruptly. Generation metadata says the maximum output tokens were exhausted.","Diagnosis: truncation. Test: increase the output token budget."),
 ("A customer reports an incorrect response. The original request and any evidence are unavailable.","Diagnosis: insufficient evidence. Test: inspect prompt and retrieval logs."),
]

def encode_case(tok,case,context,pad):
    text,answer=case
    prompt="<|im_start|>user\nDiagnose the LLM failure and propose a test. "+text+"<|im_end|>\n<|im_start|>assistant\n"
    start=tok.encode(prompt,add_special_tokens=False).ids
    full=tok.encode(prompt+answer+"<|im_end|>",add_special_tokens=False).ids
    if full[:len(start)]!=start:raise ValueError("Tokenizer changed prompt/answer boundary")
    if len(full)-1>context or len(full)<=len(start):raise ValueError("Case does not fit context; increase --context")
    tokens=np.full(context,pad,np.int32);tokens[:len(full)-1]=full[:-1]
    pos=np.arange(len(start)-1,len(full)-1,dtype=np.int32)
    labels=np.asarray(full[len(start):],np.int32)
    return tokens,pos,labels


def cpu_block(model,block,x,weights,upstream):
    """Independent same-state block reference incl. all adapter and input grads."""
    w=block["host"];scale=model.scale;grad={}
    def proj(name,z):
        a,b=weights[name+".A"],weights[name+".B"];return z@w[name].dequantize().T+scale*((z@a)@b)
    def back(name,z,dy):
        a,b=weights[name+".A"],weights[name+".B"];dh=dy@b.T
        grad[name+".A"]=scale*(z.T@dh);grad[name+".B"]=scale*((z@a).T@dy)
        return dy@w[name].dequantize()+scale*(dh@a.T)
    n1,r1=rms_with_eps(x,w["norm1"],model.eps)
    q=(proj("q",n1)+w["qb"]).reshape(1,model.t,model.hq,model.dh)
    k=(proj("k",n1)+w["kb"]).reshape(1,model.t,model.hk,model.dh)
    v=(proj("v",n1)+w["vb"]).reshape(k.shape)
    att=gqa(q,k,v,theta=model.theta).reshape(x.shape)
    h=x+proj("o",att);n2,r2=rms_with_eps(h,w["norm2"],model.eps)
    gate=proj("gate",n2);up=proj("up",n2);sig=np.float32(.5)*(1+np.tanh(np.float32(.5)*gate))
    ff=gate*sig*up;out=h+proj("down",ff)
    df=back("down",ff,upstream)
    dg=df*up*sig*(1+gate*(1-sig));du=df*gate*sig
    dn2=back("gate",n2,dg)+back("up",n2,du)
    dh,_=rms_backward(h,w["norm2"],r2,dn2);dh+=upstream
    dc=back("o",att,dh)
    _,dq,dk,dv=gqa(q,k,v,dc.reshape(q.shape),theta=model.theta)
    dn1=back("q",n1,dq.reshape(model.t,model.d))+back("k",n1,dk.reshape(model.t,model.kvd))+back("v",n1,dv.reshape(model.t,model.kvd))
    dx,_=rms_backward(x,w["norm1"],r1,dn1);dx+=dh
    return out,dx,grad


class StackPilot(LastBlock):
    def __init__(self,device,ck,first,rank,layers,cap):
        super().__init__(device,ck,first[0],int(first[2][0]),rank)
        if not 1<=layers<=self.layers:raise ValueError("Invalid trainable layer count")
        self.count=layers;self.start=self.layers-layers;self.cap=cap
        self.groups=[(self.weights,self.grads,self.m,self.v2)]
        rng=np.random.default_rng(123)
        cl=self.cl
        for i in range(1,layers):
            w={};g={};m={};v={}
            for name,shape in self.shapes.items():
                size=int(np.prod(shape));w[name]=self.alloc(size);g[name]=self.alloc(size)
                m[name]=self.alloc(size);v[name]=self.alloc(size)
                arr=rng.standard_normal(shape,dtype=np.float32)*np.float32(shape[0]**-.5) if name.endswith(".A") else np.zeros(shape,np.float32)
                cl.enqueue_copy(self.queue,w[name],arr,is_blocking=True)
                for buf in (m[name],v[name]):cl.enqueue_fill_buffer(self.queue,buf,np.float32(0),0,size*4)
            self.groups.append((w,g,m,v))
        t,d=self.t,self.d
        self.states=[self.alloc(t*d) for _ in range(layers+1)]
        self.upstream=self.alloc(t*d)
        self.p["dn1"]=self.alloc(t*d)
        self.head={k:self.alloc(size) for k,size in {"selected":cap*d,"logits":cap*self.v,
                    "dy":cap*self.v,"dselected":cap*d,"pos":cap,"labels":cap,"row_weights":cap}.items()}
        prog=cl.Program(self.ctx,EXTRA).build();self.head_program=prog
        self.gather=cl.Kernel(prog,"gather_answers");self.scatter=cl.Kernel(prog,"scatter_answers")
        if device.max_work_group_size<128 or device.max_work_item_sizes[0]<128:
            raise ValueError("Parallel vocabulary CE requires 128 work-items")
        self.ce_parallel=cl.Kernel(prog,"ce_gradient_parallel")
        self.weight_ce_rows=cl.Kernel(prog,"weight_ce_rows")
        self.queue.finish()

    def select(self,i):
        self.active=self.blocks[self.start+i]
        self.weights,self.grads,self.m,self.v2=self.groups[i]

    def project(self,name,x,out):
        a=self.ad[name];ins,outs,r,t=a["ins"],a["outs"],self.rank,self.t
        self.mm(x,self.active[name],out,t,outs,ins)
        self._matmul(x,self.weights[name+".A"],a["xa"],t,r,ins)
        self._matmul(a["xa"],self.weights[name+".B"],a["delta"],t,outs,r)
        self.op("axpy",t*outs,out,a["delta"],self.scale,np.int32(t*outs))

    def project_back(self,name,x,dy,dx):
        a=self.ad[name];ins,outs,r,t=a["ins"],a["outs"],self.rank,self.t
        mm=self._matmul;ga,gb=self.grads[name+".A"],self.grads[name+".B"]
        mm(a["xa"],dy,gb,r,outs,t,transpose_a=True)
        mm(dy,self.weights[name+".B"],a["dh"],t,r,outs,transpose_b=True)
        mm(x,a["dh"],ga,ins,r,t,transpose_a=True)
        self.top("scale_vec",ins*r,ga,self.scale);self.top("scale_vec",r*outs,gb,self.scale)
        self.base_dx(dy,self.active[name],dx,t,ins,outs)
        mm(a["dh"],self.weights[name+".A"],a["dxextra"],t,ins,r,transpose_b=True)
        self.op("axpy",t*ins,dx,a["dxextra"],self.scale,np.int32(t*ins))

    def block_forward(self,src):
        p=self.p;b=self.active;t,d,f,kv=self.t,self.d,self.f,self.kvd
        D=np.int32(d);eps=np.float32(self.eps)
        self.top("rms_forward",t,src,b["norm1"],p["n1"],p["r1"],D,eps)
        for name,n in (("q",d),("k",kv),("v",kv)):
            self.project(name,p["n1"],p[name]);self.op("qwen_bias",t*n,p[name],b[name+"b"],np.int32(n))
        self.engine.forward(p["q"],p["k"],p["v"],p["att"])
        self.project("o",p["att"],p["h"]);self.op("axpy",t*d,p["h"],src,np.float32(1),np.int32(t*d))
        self.top("rms_forward",t,p["h"],b["norm2"],p["n2"],p["r2"],D,eps)
        self.project("gate",p["n2"],p["gate"]);self.project("up",p["n2"],p["up"])
        self.op("qwen_swiglu",t*f,p["gate"],p["up"],p["ff"])
        self.project("down",p["ff"],p["out"]);self.op("axpy",t*d,p["out"],p["h"],np.float32(1),np.int32(t*d))

    def block_backward(self,src):
        p=self.p;b=self.active;t,d,f=self.t,self.d,self.f;D=np.int32(d)
        self.top("copy_vec",t*d,self.upstream,p["do"])
        self.project_back("down",p["ff"],p["do"],p["dff"])
        self.top("swiglu_gradient",t*f,p["gate"],p["up"],p["dff"],p["dg"],p["du"])
        self.project_back("gate",p["n2"],p["dg"],p["dn2"])
        self.project_back("up",p["n2"],p["du"],p["tmp"])
        self.op("axpy",t*d,p["dn2"],p["tmp"],np.float32(1),np.int32(t*d))
        self.top("rms_backward",t,p["h"],b["norm2"],p["r2"],p["dn2"],p["dh"],D)
        self.op("axpy",t*d,p["dh"],p["do"],np.float32(1),np.int32(t*d))
        self.project_back("o",p["att"],p["dh"],p["datt"])
        self.engine.backward(p["datt"],p["dq"],p["dk"],p["dv"])
        for i,name in enumerate(("q","k","v")):
            self.project_back(name,p["n1"],p["d"+name],p["dn1"] if i==0 else p["tmp"])
            if i:self.op("axpy",t*d,p["dn1"],p["tmp"],np.float32(1),np.int32(t*d))
        self.top("rms_backward",t,src,b["norm1"],p["r1"],p["dn1"],self.upstream,D)
        self.op("axpy",t*d,self.upstream,p["dh"],np.float32(1),np.int32(t*d))

    def forward_case(self,case):
        tokens,pos,labels=case;t,d=self.t,self.d;H=self.head;cl=self.cl
        n=labels.size
        if tokens.shape!=(t,) or not 1<=n<=self.cap or pos.size!=n:raise ValueError("Invalid case shape")
        cl.enqueue_copy(self.queue,self.ids,tokens,is_blocking=True)
        cl.enqueue_copy(self.queue,H["pos"],pos,is_blocking=True)
        cl.enqueue_copy(self.queue,H["labels"],labels,is_blocking=True)
        self.op("quant_embed",t*d,self.ids,*self.embedding,self.work["x"],np.int32(d),np.int32(64))
        for block in self.blocks[:self.start]:self.layer(block)
        self.top("copy_vec",t*d,self.work["x"],self.states[0])
        for i in range(self.count):
            self.select(i);self.block_forward(self.states[i])
            self.top("copy_vec",t*d,self.p["out"],self.states[i+1])
        self.top("rms_forward",t,self.states[-1],self.final_norm,self.p["fin"],self.p["rf"],np.int32(d),np.float32(self.eps))
        self.gather(self.queue,(n*d,),None,self.p["fin"],H["pos"],H["selected"],np.int32(d))
        self.mm(H["selected"],self.embedding,H["logits"],n,self.v,d)
        return self.read(H["logits"],(n,self.v))

    def backward_case(self,case,logits,audit=False,token_weights=None):
        pos,labels=case[1:];n=len(labels);H=self.head;t,d=self.t,self.d
        self.ce_parallel(self.queue,(n*128,),(128,),H["logits"],H["labels"],H["dy"],np.int32(n),np.int32(self.v))
        row_scale=None
        if token_weights is not None:
            weights=np.asarray(token_weights,dtype=np.float32)
            if weights.shape!=(n,) or not np.isfinite(weights).all() or np.any(weights<=0):
                raise ValueError("Token weights must be positive and finite")
            row_scale=weights*np.float32(n/weights.sum(dtype=np.float64))
            self.cl.enqueue_copy(self.queue,H["row_weights"],row_scale,is_blocking=True)
            self.weight_ce_rows(self.queue,(n*self.v,),None,H["dy"],H["row_weights"],np.int32(self.v))
        self.base_dx(H["dy"],self.embedding,H["dselected"],n,d,self.v)
        self.scatter(self.queue,(t*d,),None,H["dselected"],H["pos"],self.p["dfin"],np.int32(d),np.int32(n))
        self.top("rms_backward",t,self.states[-1],self.final_norm,self.p["rf"],self.p["dfin"],self.upstream,np.int32(d))
        if audit:
            z=logits-logits.max(1,keepdims=True);dy=np.exp(z);dy/=dy.sum(1,keepdims=True)
            dy[np.arange(n),labels]-=1;dy/=np.float32(n)
            if row_scale is not None:dy*=row_scale[:,None]
            np.testing.assert_allclose(self.read(H["dy"],(n,self.v)),dy,rtol=3e-3,atol=2e-6)
            dselected=np.zeros((n,d),np.float32)
            for start in range(0,self.v,2048):
                stop=min(start+2048,self.v);dselected+=dy[:,start:stop]@rows_of(self.embedding_host,np.arange(start,stop))
            np.testing.assert_allclose(self.read(H["dselected"],(n,d)),dselected,rtol=5e-3,atol=2e-5)
            dfin=self.read(self.p["dfin"],(t,d));masked=np.ones(t,bool);masked[pos]=False
            np.testing.assert_array_equal(dfin[masked],np.zeros_like(dfin[masked]))
            print("Full-vocabulary CE and answer-only head gradient / prompt-padding mask: PASS"+(" (weighted)" if row_scale is not None else ""))
        for i in reversed(range(self.count)):
            self.select(i)
            if audit:
                x=self.read(self.states[i],(t,d));up=self.read(self.upstream,(t,d))
                expected,dx,gr=cpu_block(self,self.active,x,self.snapshot(self.weights),up)
            # Recompute each block from its saved input using the unchanged adapters.
            self.block_forward(self.states[i]);self.block_backward(self.states[i])
            if audit:
                np.testing.assert_allclose(self.read(self.p["out"],(t,d)),expected,rtol=4e-3,atol=4e-3)
                np.testing.assert_allclose(self.read(self.upstream,(t,d)),dx,rtol=1e-2,atol=2e-4)
                errors=[]
                for k,v in self.snapshot(self.grads).items():
                    err=float(np.linalg.norm(v-gr[k])/(np.linalg.norm(gr[k])+1e-8))
                    if not np.isfinite(err) or (err>.02 and np.max(np.abs(v-gr[k]))>2e-5):
                        raise AssertionError(f"layer {self.start+i} {k} gradient relative error {err}")
                    errors.append(err)
                print(f"Layer {self.start+i}: 14 adapter + inter-layer input gradient audit PASS, max relative L2={max(errors):.3g}")

    def apply_updates(self,lr,audit=False):
        expected=[]
        if audit:
            for i in range(self.count):
                self.select(i);w=self.snapshot(self.weights);opt=AdamW(w)
                opt.t=self.stepnum;opt.m=self.snapshot(self.m);opt.v=self.snapshot(self.v2)
                updated=opt.step(w,self.snapshot(self.grads),lr)
                expected.append((updated,opt.m,opt.v))
        self.stepnum+=1;c1,c2=corrections(self.stepnum)
        for i in range(self.count):
            self.select(i)
            for k,shape in self.shapes.items():
                n=int(np.prod(shape))
                self.adam(self.queue,(n,),None,self.weights[k],self.grads[k],self.m[k],self.v2[k],
                          lr,BETA1,BETA2,c1,c2,EPSILON,np.float32(.01),np.int32(n))
        self.queue.finish()
        if audit:
            for i in range(self.count):
                self.select(i)
                for group,ref in zip((self.weights,self.m,self.v2),expected[i]):
                    for k,value in self.snapshot(group).items():
                        np.testing.assert_allclose(value,ref[k],rtol=3e-3,atol=2e-6,err_msg=k)
            print('Shared AdamW update counter and all adapter weights/moments: PASS')


def stats(logits,labels):
    z=logits-logits.max(1,keepdims=True);n=len(labels)
    total=float((np.log(np.exp(z).sum(1))-z[np.arange(n),labels]).sum())
    correct=int((logits.argmax(1)==labels).sum())
    return total,correct,n

def evaluate(model,cases):
    totals=np.zeros(3,np.float64)
    for case in cases:totals+=stats(model.forward_case(case),case[2])
    return totals[0]/totals[2],totals[1]/totals[2],int(totals[2])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",required=True);p.add_argument("--device",default="Iceland")
    p.add_argument("--context",type=int,default=96);p.add_argument("--layers",type=int,default=2)
    p.add_argument("--rank",type=int,default=8);p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--save-dir",help="Optional new directory for local experimental adapters and metrics")
    a=p.parse_args()
    if a.save_dir and Path(a.save_dir).exists():p.error("save-dir already exists; choose a new directory")
    if not 32<=a.context<=128 or not 1<=a.layers<=4 or not 2<=a.rank<=16 or not 1<=a.epochs<=5:
        p.error("context 32..128, layers 1..4, rank 2..16, epochs 1..5")
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path(a.model_dir)/"tokenizer.json"))
    if not hasattr(tok,"encode"):tok=tok.compile()
    ck=Checkpoint(a.model_dir);pad=ck.config["eos_token_id"]
    train=[encode_case(tok,c,a.context,pad) for c in TRAIN];valid=[encode_case(tok,c,a.context,pad) for c in VALID]
    cap=max(len(c[2]) for c in train+valid)
    devices=[d for d in gpu_devices() if a.device.lower() in d.name.lower()]
    if len(devices)!=1:raise SystemExit("Select one GPU")
    model=StackPilot(devices[0],ck,train[0],a.rank,a.layers,cap)
    count=sum(int(np.prod(s)) for s in model.shapes.values())*a.layers
    print(f"Frozen parameters={model.param_count:,}; adapters={count:,}; train last {a.layers} layers")
    print(f"Train={len(train)}, validation={len(valid)}, context={a.context}, max answer positions={cap}")
    print(f"Logical GPU buffers={model.bytes/1024**2:.2f} MiB")
    print("Tiny synthetic fixtures; teacher-forced token accuracy, no generation or verified treatment evaluation.")
    initial=model.forward_case(train[0]);model.backward_case(train[0],initial,audit=True)
    baseline=evaluate(model,valid)
    print("Base validation (loss, token accuracy, answer tokens):",baseline,flush=True)
    history=[]
    rng=np.random.default_rng(42);lr=np.float32(.0002);times=[]
    for epoch in range(a.epochs):
        agg=np.zeros(3,np.float64)
        for i in rng.permutation(len(train)):
            case=train[i];start=time.perf_counter();logits=model.forward_case(case)
            model.backward_case(case,logits);model.apply_updates(lr,audit=model.stepnum==0)
            times.append(time.perf_counter()-start);s=stats(logits,case[2]);agg+=s
            print(f"Update {model.stepnum}: answer CE={s[0]/s[2]:.4f} tokens={s[2]} step={times[-1]:.3f}s",flush=True)
        print(f"Epoch {epoch+1} training CE={agg[0]/agg[2]:.4f} token accuracy={agg[1]/agg[2]:.4f}")
        validation=evaluate(model,valid)
        history.append({"epoch":epoch+1,"train_ce":float(agg[0]/agg[2]),"train_token_accuracy":float(agg[1]/agg[2]),"validation":list(validation)})
        print("Validation (loss, token accuracy, answer tokens):",validation,flush=True)
    logits=model.forward_case(train[0]);model.backward_case(train[0],logits,audit=True)
    print(f"Median full example training step={np.median(times):.3f} s")
    if a.save_dir:
        folder=Path(a.save_dir);folder.mkdir(parents=True,exist_ok=False)
        state={}
        for i in range(model.count):
            model.select(i)
            state.update({f"layer_{model.start+i}.{k}":v for k,v in model.snapshot(model.weights).items()})
        np.savez(folder/"pilot_adapters.npz",**state)
        report={"base_checkpoint":str(a.model_dir),"quantization":"symmetric INT4 group64", "rank":a.rank,"alpha":2*a.rank, "layers":list(range(model.start,model.layers)), "baseline_validation":list(baseline),"history":history,"median_training_step_seconds":float(np.median(times)),"scope":"synthetic pilot; not PEFT format or validated diagnostic model"}
        (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("Saved local experimental adapters and report:",folder)
    print("Pilot finished; validation is tiny and templated, not evidence of production diagnostic competence.")

if __name__=="__main__":main()
