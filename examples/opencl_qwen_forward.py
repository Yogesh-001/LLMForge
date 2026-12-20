"""Checkpoint-backed Qwen2.5 quantized inference on OpenCL, no torch required.

All 24 layers, tied word embeddings and last-token vocabulary projection.
Dense, unpadded single sequence; no KV cache, generation loop or training.
Base weights use custom symmetric group-64 INT4 (not NF4/GGUF).
"""
import argparse
import time
from pathlib import Path
import numpy as np
from llmforge.opencl_backend import gpu_devices
from llmforge.opencl_lora import SOURCE as LINEAR_SOURCE
from llmforge.opencl_gqa import OpenCLGQA, reference as gqa_reference
from llmforge.qwen_checkpoint import Checkpoint, rows_of

EXTRA=r"""
__kernel void quant_embed(__global const int *ids,__global const uchar *packed,
    __global const float *scales,__global float *out,int d,int group){
    int i=get_global_id(0),row=i/d,z=i%d;
    out[i]=unpack4(packed,scales,ids[row]*d+z,group);
}
__kernel void qwen_norm(__global const float *x,__global const float *g,
    __global float *y,int d,float eps){
    int row=get_global_id(0);float ss=0;
    for(int i=0;i<d;i++){float v=x[row*d+i];ss+=v*v;}
    float inv=rsqrt(ss/(float)d+eps);
    for(int i=0;i<d;i++)y[row*d+i]=x[row*d+i]*inv*g[i];
}
__kernel void qwen_bias(__global float *x,__global const float *bias,int d){
    int i=get_global_id(0);x[i]+=bias[i%d];
}
__kernel void qwen_swiglu(__global const float *g,__global const float *u,__global float *out){
    int i=get_global_id(0);float s=0.5f*(1.0f+tanh(0.5f*g[i]));out[i]=g[i]*s*u[i];
}
__kernel void qwen_last(__global const float *x,__global float *out,int offset){
    int i=get_global_id(0);out[i]=x[offset+i];
}
"""


def norm(x,g,eps):
    return x*(np.float32(1)/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(eps)))*g


def cpu_block(x,layer,hq,hk,dh,theta,eps):
    """Independent NumPy reference on the dequantized *same* checkpoint."""
    w=layer["host"]
    def project(x,name):return x@w[name].dequantize().T
    a=norm(x,w["norm1"],eps)
    q=(project(a,"q")+w["qb"]).reshape(1,len(x),hq,dh)
    k=(project(a,"k")+w["kb"]).reshape(1,len(x),hk,dh)
    v=(project(a,"v")+w["vb"]).reshape(1,len(x),hk,dh)
    h=x+project(gqa_reference(q,k,v,theta=theta).reshape(x.shape),"o")
    z=norm(h,w["norm2"],eps)
    gate=project(z,"gate");up=project(z,"up")
    return h+project(gate*(.5*(1+np.tanh(.5*gate)))*up,"down")


class QwenForward:
    def __init__(self,device,checkpoint,tokens):
        import pyopencl as cl
        self.cl=cl; self.ck=checkpoint; c=checkpoint.config
        if c["model_type"]!="qwen2" or not c["tie_word_embeddings"] or c.get("use_sliding_window",False):
            raise ValueError("Expected tied dense Qwen2 checkpoint")
        if c["hidden_act"]!="silu":raise ValueError("Expected SwiGLU")
        self.d=c["hidden_size"];self.f=c["intermediate_size"];self.hq=c["num_attention_heads"]
        self.hk=c["num_key_value_heads"];self.layers=c["num_hidden_layers"];self.v=c["vocab_size"]
        self.dh=self.d//self.hq; self.kvd=self.hk*self.dh;self.theta=c["rope_theta"];self.eps=c["rms_norm_eps"]
        if (self.d%self.hq or self.hq%self.hk or self.dh%2 or any(z%64 for z in (self.d,self.f,self.kvd,self.v))):
            raise ValueError("Unsupported head or INT4 group dimensions")
        if device.max_work_group_size<256 or min(device.max_work_item_sizes[:2])<16 or device.local_mem_size<2048:
            raise ValueError("16x16 tile unsupported")
        self.tokens=np.ascontiguousarray(tokens,np.int32)
        if self.tokens.ndim!=1 or not 1<=len(self.tokens)<=min(256, c['max_position_embeddings']) or self.tokens.min()<0 or self.tokens.max()>=self.v:
            raise ValueError("Expected 1..256 valid tokens within checkpoint context limit")
        self.t=len(tokens); self.ctx=cl.Context([device]);self.queue=cl.CommandQueue(self.ctx)
        self.program=cl.Program(self.ctx,LINEAR_SOURCE+EXTRA).build(options=["-DTILE=16"])
        self.kernel={k:cl.Kernel(self.program,k) for k in ("qgemm","axpy","quant_embed","qwen_norm","qwen_bias","qwen_swiglu","qwen_last")}
        self.engine=OpenCLGQA(device,1,self.t,self.hq,self.hk,self.dh,self.theta,self.ctx,self.queue)
        self.bytes=self.engine.scratch_bytes;self.param_count=0
        self.ids=self.upload(self.tokens)
        self.embedding_host,self.embedding=self.matrix("model.embed_tokens.weight",(self.v,self.d))
        self.blocks=[]
        print(f"Embedding packed: {self.embedding_host.nbytes/1024**2:.2f} MiB")
        for i in range(self.layers):
            p=f"model.layers.{i}."
            names={"q":("self_attn.q_proj.weight",(self.d,self.d)),
                   "k":("self_attn.k_proj.weight",(self.kvd,self.d)),
                   "v":("self_attn.v_proj.weight",(self.kvd,self.d)),
                   "o":("self_attn.o_proj.weight",(self.d,self.d)),
                   "gate":("mlp.gate_proj.weight",(self.f,self.d)),
                   "up":("mlp.up_proj.weight",(self.f,self.d)),
                   "down":("mlp.down_proj.weight",(self.d,self.f))}
            block={"host":{}}
            for name,(suffix,shape) in names.items():
                block["host"][name],block[name]=self.matrix(p+suffix,shape)
            vectors={"qb":("self_attn.q_proj.bias",self.d),"kb":("self_attn.k_proj.bias",self.kvd),
                     "vb":("self_attn.v_proj.bias",self.kvd),"norm1":("input_layernorm.weight",self.d),
                     "norm2":("post_attention_layernorm.weight",self.d)}
            for name,(suffix,size) in vectors.items():
                block["host"][name],block[name]=self.vector(p+suffix,size)
            self.blocks.append(block)
            if (i+1)%4==0 or i+1==self.layers:print(f"Loaded {i+1}/{self.layers} layers",flush=True)
        self.final_host,self.final_norm=self.vector("model.norm.weight",self.d)
        t,d,f=self.t,self.d,self.f
        sizes={k:t*d for k in ("x","xn","q","att","tmp")}
        sizes.update({"k":t*self.kvd,"v":t*self.kvd,"gate":t*f,"up":t*f,"ff":t*f,"last":d,"logits":self.v})
        self.work={name:self.alloc(count) for name,count in sizes.items()}
        for buf in self.work.values():cl.enqueue_fill_buffer(self.queue,buf,np.float32(0),0,buf.size)
        self.queue.finish()

    def upload(self,a):
        a=np.ascontiguousarray(a);self.bytes+=a.nbytes
        return self.cl.Buffer(self.ctx,self.cl.mem_flags.READ_ONLY|self.cl.mem_flags.COPY_HOST_PTR,hostbuf=a)

    def alloc(self,count):
        self.bytes+=count*4
        return self.cl.Buffer(self.ctx,self.cl.mem_flags.READ_WRITE,count*4)

    def matrix(self,name,shape):
        if self.ck.shape(name)!=shape:raise ValueError(f"Shape mismatch: {name}")
        a=self.ck.packed(name)
        self.param_count+=int(np.prod(shape))
        return a,(self.upload(a.packed),self.upload(a.scales))

    def vector(self,name,size):
        if self.ck.shape(name)!=(size,):raise ValueError(f"Shape mismatch: {name}")
        a=self.ck.read(name);self.param_count+=size
        return a,self.upload(a)

    def read(self,buf,shape):
        out=np.empty(shape,np.float32);self.cl.enqueue_copy(self.queue,out,buf,is_blocking=True);return out

    def op(self,name,count,*args):self.kernel[name](self.queue,(count,),None,*args)

    def mm(self,x,w,out,m,n,k):
        pad=lambda v:((v+15)//16)*16
        # Checkpoint matrices are stored [out,in]; use transposed quantized GEMM.
        self.kernel["qgemm"](self.queue,(pad(n),pad(m)),(16,16),x,*w,out,
                             *map(np.int32,(m,n,k,1,64)))

    def layer(self,block):
        t,d,f,kvd=self.t,self.d,self.f,self.kvd;a=self.work
        self.op("qwen_norm",t,a["x"],block["norm1"],a["xn"],np.int32(d),np.float32(self.eps))
        for name,n in (("q",d),("k",kvd),("v",kvd)):
            self.mm(a["xn"],block[name],a[name],t,n,d)
            self.op("qwen_bias",t*n,a[name],block[name+"b"],np.int32(n))
        self.engine.forward(a["q"],a["k"],a["v"],a["att"])
        self.mm(a["att"],block["o"],a["tmp"],t,d,d)
        self.op("axpy",t*d,a["x"],a["tmp"],np.float32(1),np.int32(t*d))
        self.op("qwen_norm",t,a["x"],block["norm2"],a["xn"],np.int32(d),np.float32(self.eps))
        self.mm(a["xn"],block["gate"],a["gate"],t,f,d);self.mm(a["xn"],block["up"],a["up"],t,f,d)
        self.op("qwen_swiglu",t*f,a["gate"],a["up"],a["ff"])
        self.mm(a["ff"],block["down"],a["tmp"],t,d,f)
        self.op("axpy",t*d,a["x"],a["tmp"],np.float32(1),np.int32(t*d))

    def forward(self,audit=False):
        t,d=self.t,self.d;a=self.work
        self.op("quant_embed",t*d,self.ids,*self.embedding,a["x"],np.int32(d),np.int32(64))
        if audit:
            np.testing.assert_allclose(self.read(a["x"],(t,d)),rows_of(self.embedding_host,self.tokens),rtol=1e-6,atol=1e-7)
        for i,block in enumerate(self.blocks):
            if audit:before=self.read(a["x"],(t,d))
            self.layer(block)
            if audit:
                expected=cpu_block(before,block,self.hq,self.hk,self.dh,self.theta,self.eps)
                actual=self.read(a["x"],(t,d))
                np.testing.assert_allclose(actual,expected,rtol=3e-3,atol=3e-3,err_msg=f"layer {i}")
                if (i+1)%4==0 or i+1==self.layers:print(f"Audited {i+1}/{self.layers} real checkpoint layers",flush=True)
        if audit:before=self.read(a["x"],(t,d))
        self.op("qwen_norm",t,a["x"],self.final_norm,a["xn"],np.int32(d),np.float32(self.eps))
        self.op("qwen_last",d,a["xn"],a["last"],np.int32((t-1)*d))
        self.mm(a["last"],self.embedding,a["logits"],1,self.v,d)
        logits=self.read(a["logits"],(self.v,))
        if not np.isfinite(logits).all():raise AssertionError("Non-finite logits")
        if audit:
            hidden=norm(before,self.final_host,self.eps)[-1]
            np.testing.assert_allclose(self.read(a["last"],(d,)),hidden,rtol=3e-3,atol=3e-3)
            expected=np.empty(self.v,np.float32)
            for start in range(0,self.v,2048):
                stop=min(start+2048,self.v)
                expected[start:stop]=rows_of(self.embedding_host,np.arange(start,stop))@hidden
            np.testing.assert_allclose(logits,expected,rtol=4e-3,atol=4e-3,err_msg="vocabulary")
            print("All layer same-state checks and full vocabulary logits: PASS")
        return logits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",required=True)
    p.add_argument("--device",default="Iceland")
    p.add_argument("--text",default="The capital of France is")
    p.add_argument("--ids",nargs="+",type=int)
    p.add_argument("--no-audit",action="store_true",help="Skip CPU same-state checks (not recommended for first run)")
    args=p.parse_args()
    tok=None
    if args.ids is None:
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(Path(args.model_dir)/"tokenizer.json"))
        # Tokenizers v1 separates the editable config from encode/decode.
        if not hasattr(tok, "encode"):
            tok=tok.compile()
        ids=tok.encode(args.text,add_special_tokens=False).ids
    else:ids=args.ids
    devices=[d for d in gpu_devices() if args.device.lower() in d.name.lower()]
    if len(devices)!=1:raise SystemExit("Select one GPU with --device")
    print("GPU:",devices[0].name," | prompt tokens:",len(ids))
    ck=Checkpoint(args.model_dir)
    begin=time.perf_counter();model=QwenForward(devices[0],ck,ids)
    print(f"Actual resident checkpoint parameters={model.param_count:,}")
    print(f"Logical OpenCL buffers={model.bytes/1024**2:.2f} MiB (not peak driver memory)")
    print(f"Quantize/load time={time.perf_counter()-begin:.2f} s")
    if not args.no_audit:model.forward(audit=True)
    begin=time.perf_counter();logits=model.forward()
    print(f"Unaudited complete forward wall time={time.perf_counter()-begin:.3f} s")
    top=np.argsort(logits)[-5:][::-1]
    for i in top:
        print(f"token={i} logit={logits[i]:.5f}"+(f" text={tok.decode([int(i)])!r}" if tok else ""))
    print("Checkpoint-backed quantized inference complete; no weights updated.")
    print("Same-quantization NumPy audits do not establish agreement with the original full-precision HF model.")

if __name__=="__main__":main()
