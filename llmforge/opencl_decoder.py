"""Single-head, one-block post-norm causal decoder with manual FP32 backprop.

The last-position-only computation is equivalent to the corresponding
one-block decoder output for that position. This includes the attention,
residual, RMSNorm, SwiGLU feed-forward and output projection. No stacking,
KV cache or general generation pipeline is implemented by this experiment.
"""
import numpy as np
from .opencl_attention import (
    ATTENTION_SOURCE, NAMES as ATTENTION_NAMES, init_weights as attention_init,
    attention_features, OpenCLAttentionTrainer
)
from .opencl_backend import _lr
from .opencl_optimizer import ADAMW_SOURCE, BETA1, BETA2, EPSILON, corrections, decay_for, valid_decay

NAMES = ATTENTION_NAMES + ("G1", "G2", "F1", "F2", "F3")
EPS = np.float32(1e-5)
DECODER_SOURCE = ATTENTION_SOURCE + r"""
// Two-stage embedding-gradient reduction. Build ordered token-position lists
// once per token instead of scanning all positions for every embedding dim.
__kernel void token_positions(__global const int *ids, __global int *positions,
    __global int *counts, int bt) {
    int token=get_global_id(0), n=0;
    for(int j=0;j<bt;++j) if(ids[j]==token) positions[token*bt+n++]=j;
    counts[token]=n;
}
__kernel void indexed_embedding_gradient(__global const int *positions,
    __global const int *counts, __global const float *dx,
    __global float *de, int bt, int d) {
    int i=get_global_id(0), token=i/d, dim=i%d;
    float sum=0.0f;
    for(int j=0;j<counts[token];++j)
        sum+=dx[positions[token*bt+j]*d+dim];
    de[i]=sum;
}
__kernel void rms_forward(__global const float *x, __global const float *g,
    __global float *out, __global float *inverse, const int d, const float eps) {
    int row=get_global_id(0), base=row*d;
    float ss=0.0f;
    for(int i=0;i<d;++i) ss+=x[base+i]*x[base+i];
    float r=rsqrt(ss/(float)d+eps);
    inverse[row]=r;
    for(int i=0;i<d;++i) out[base+i]=x[base+i]*r*g[i];
}
__kernel void rms_backward(__global const float *x, __global const float *g,
    __global const float *inverse, __global const float *dy, __global float *dx,
    const int d) {
    int row=get_global_id(0), base=row*d;
    float r=inverse[row], dot=0.0f;
    for(int i=0;i<d;++i) dot+=dy[base+i]*g[i]*x[base+i];
    dot/= (float)d;
    for(int i=0;i<d;++i) dx[base+i]=r*dy[base+i]*g[i]-x[base+i]*r*r*r*dot;
}
__kernel void rms_scale_grad(__global const float *x, __global const float *inv,
    __global const float *dy, __global float *dg, int b, int d) {
    int i=get_global_id(0);
    float sum=0.0f;
    for(int r=0;r<b;++r) sum+=dy[r*d+i]*x[r*d+i]*inv[r];
    dg[i]=sum;
}
__kernel void swiglu(__global const float *a, __global const float *u, __global float *out) {
    int i=get_global_id(0);
    float s=0.5f*(1.0f+tanh(0.5f*a[i]));
    out[i]=a[i]*s*u[i];
}
__kernel void swiglu_gradient(__global const float *a,__global const float *u,
    __global const float *df,__global float *da,__global float *du) {
    int i=get_global_id(0);
    float s=0.5f*(1.0f+tanh(0.5f*a[i]));
    da[i]=df[i]*u[i]*s*(1.0f+a[i]*(1.0f-s));
    du[i]=df[i]*a[i]*s;
}
"""


def init_weights(vocab,context,width,ffn_width,seed=42):
    if ffn_width<2:raise ValueError("FFN width must be >= 2")
    w=attention_init(vocab,context,width,seed)
    rng=np.random.default_rng(seed+1)
    w["G1"]=np.ones((1,width),dtype=np.float32)
    w["G2"]=np.ones((1,width),dtype=np.float32)
    for name,shape in (("F1",(width,ffn_width)),("F2",(width,ffn_width)),("F3",(ffn_width,width))):
        w[name]=rng.normal(scale=.1,size=shape).astype(np.float32)
    return w


def rms(x,g):
    inv=np.float32(1)/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+EPS)
    return x*inv*g,inv


def rms_backward(x,g,inv,dy):
    weighted=dy*g
    dx=inv*weighted-x*inv**3*np.mean(weighted*x,axis=-1,keepdims=True)
    dg=np.sum(dy*x*inv,axis=0,keepdims=True)
    return dx,dg


def forward(ids,w):
    a=attention_features(ids,w)
    h=a[-1]
    n1,r1=rms(h,w["G1"])
    gate=n1@w["F1"]
    up=n1@w["F2"]
    sigmoid=np.float32(.5)*(np.float32(1)+np.tanh(gate*np.float32(.5)))
    f=gate*sigmoid*up
    residual=f@w["F3"]+n1
    n2,r2=rms(residual,w["G2"])
    return n2@w["U"],(a,n1,r1,gate,up,sigmoid,f,residual,n2,r2)


def objective(ids,labels,w):
    z,_=forward(ids,w)
    shifted=z-z.max(1,keepdims=True)
    losses=np.log(np.exp(shifted).sum(1))-shifted[np.arange(len(ids)),labels]
    return {"loss":float(losses.mean()),"accuracy":float((z.argmax(1)==labels).mean()),"examples":len(ids)}


def gradients(ids,labels,w):
    z,(att,n1,r1,gate,up,sigmoid,f,residual,n2,r2)=forward(ids,w)
    x,last,q,k,v,p,c,h=att
    b,t,d=x.shape
    dz=np.exp(z-z.max(1,keepdims=True))
    dz/=dz.sum(1,keepdims=True)
    dz[np.arange(b),labels]-=1
    dz/=np.float32(b)
    g={"U":n2.T@dz}
    dn2=dz@w["U"].T
    dr,g["G2"]=rms_backward(residual,w["G2"],r2,dn2)
    g["F3"]=f.T@dr
    df=dr@w["F3"].T
    da=df*up*sigmoid*(1+gate*(1-sigmoid))
    du=df*gate*sigmoid
    g["F1"]=n1.T@da
    g["F2"]=n1.T@du
    dn1=da@w["F1"].T+du@w["F2"].T+dr
    dh,g["G1"]=rms_backward(h,w["G1"],r1,dn1)
    g["O"]=c.T@dh
    dc=dh@w["O"].T
    dp=(dc[:,None,:]*v).sum(-1)
    ds=p*(dp-(dp*p).sum(1,keepdims=True))*np.float32(d**-0.5)
    dq=(ds[:,:,None]*k).sum(1)
    dk=ds[:,:,None]*q[:,None,:]
    dv=p[:,:,None]*dc[:,None,:]
    g["Q"]=last.T@dq
    g["K"]=x.reshape(-1,d).T@dk.reshape(-1,d)
    g["V"]=x.reshape(-1,d).T@dv.reshape(-1,d)
    dx=dk@w["K"].T+dv@w["V"].T
    dx[:,-1,:]+=dq@w["Q"].T+dh
    g["E"]=np.zeros_like(w["E"]); np.add.at(g["E"],ids,dx)
    g["P"]=dx.sum(0)
    return g


def numpy_step(ids,labels,w,lr):
    g=gradients(ids,labels,w)
    return {name:w[name]-np.float32(lr)*g[name] for name in NAMES}


class OpenCLDecoderTrainer(OpenCLAttentionTrainer):
    def __init__(self,device,ids,labels,w,tile=16,optimizer="sgd",weight_decay=.01,embedding_grad="scan"):
        if embedding_grad not in ("scan","indexed"):raise ValueError("Unknown embedding gradient mode")
        self.embedding_grad=embedding_grad
        if optimizer not in ("sgd","adamw"):raise ValueError("Unknown optimizer")
        self.optimizer=optimizer
        self.weight_decay=valid_decay(weight_decay)
        super().__init__(device,ids,labels,{name:w[name] for name in ATTENTION_NAMES},
                         tile=tile,kernel_source=DECODER_SOURCE+(ADAMW_SOURCE if optimizer=="adamw" else ""))
        b,d=self.b,self.d
        self.f=w["F1"].shape[1]
        f=self.f
        extra={"G1":(1,d),"G2":(1,d),"F1":(d,f),"F2":(d,f),"F3":(f,d)}
        mf=self.cl.mem_flags
        for name,shape in extra.items():
            value=w[name]
            if value.shape!=shape or value.dtype!=np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid {name}")
            self.shapes[name]=shape
            self.w[name]=self.cl.Buffer(self.context,mf.READ_WRITE|mf.COPY_HOST_PTR,
                                       hostbuf=np.ascontiguousarray(value))
            self.g[name]=self.cl.Buffer(self.context,mf.READ_WRITE,value.nbytes)
        for name in ("rms_forward","rms_backward","rms_scale_grad","swiglu","swiglu_gradient"):
            setattr(self,name,self.cl.Kernel(self.program,name))
        for name,size in {"n1":b*d,"n2":b*d,"r1":b,"r2":b,"gate":b*f,"up":b*f,
                          "f":b*f,"residual":b*d,"dn2":b*d,"dr":b*d,"df":b*f,
                          "da":b*f,"du":b*f,"dn1":b*d,"dn1b":b*d}.items():
            self.buf[name]=self.cl.Buffer(self.context,mf.READ_WRITE,size*4)

        if self.embedding_grad=="indexed":
            bt=self.b*self.t
            nbytes=self.v*bt*4
            # Prototype uses a dense worst-case position table; bound memory.
            if nbytes>min(int(device.max_mem_alloc_size),64*1024**2):
                raise ValueError("Indexed embedding position table exceeds 64 MiB or device allocation limit")
            self.token_positions=self.cl.Kernel(self.program,"token_positions")
            self.indexed_embedding_gradient=self.cl.Kernel(self.program,"indexed_embedding_gradient")
            self.buf["token_positions"]=self.cl.Buffer(self.context,mf.READ_WRITE,nbytes)
            self.buf["token_counts"]=self.cl.Buffer(self.context,mf.READ_WRITE,self.v*4)

        if self.optimizer=="adamw":
            self.adamw_update=self.cl.Kernel(self.program,"adamw_update")
            self.m={k:self.cl.Buffer(self.context,mf.READ_WRITE,int(np.prod(shape))*4)
                    for k,shape in self.shapes.items()}
            self.v2={k:self.cl.Buffer(self.context,mf.READ_WRITE,int(np.prod(shape))*4)
                     for k,shape in self.shapes.items()}
            self.reset_optimizer()

    def reset_optimizer(self):
        """Clear AdamW moments and step index (does not touch weights)."""
        self.optimizer_step=0
        if self.optimizer=="adamw":
            for buffers in (self.m,self.v2):
                for k,buf in buffers.items():
                    self.cl.enqueue_fill_buffer(self.queue,buf,np.float32(0),0,int(np.prod(self.shapes[k]))*4)
            self.finish()

    def set_batch(self, ids, labels):
        """Replace only input/label buffers; parameters and scratch space stay resident."""
        ids, labels = np.asarray(ids), np.asarray(labels)
        if ids.shape != (self.b,self.t) or labels.shape != (self.b,):
            raise ValueError("Batch shape must match trainer allocation")
        if ids.dtype.kind not in "iu" or labels.dtype.kind not in "iu":
            raise ValueError("IDs and labels must be integers")
        if (ids.min()<0 or ids.max()>=self.v or labels.min()<0 or
                labels.max()>=self.v or (ids[:,-1]==0).any()):
            raise ValueError("Invalid IDs or last-position padding")
        self.cl.enqueue_copy(self.queue,self.ids,np.ascontiguousarray(ids,np.int32),is_blocking=True)
        self.cl.enqueue_copy(self.queue,self.labels,np.ascontiguousarray(labels,np.int32),is_blocking=True)

    def step(self,lr):
        lr=_lr(lr)
        b,t,d,v,f=self.b,self.t,self.d,self.v,self.f
        B,T,D,V=map(np.int32,(b,t,d,v))
        bt=b*t
        a,w,g=self.buf,self.w,self.g
        q=self.queue
        def op(kernel,size,*args):
            kernel(q,(size,),None,*args)
        mm=self._matmul
        op(self.embed,bt*d,self.ids,w["E"],w["P"],a["x"],T,D)
        op(self.last_position,b*d,a["x"],a["last"],T,D)
        mm(a["last"],w["Q"],a["q"],b,d,d)
        mm(a["x"],w["K"],a["k"],bt,d,d)
        mm(a["x"],w["V"],a["v"],bt,d,d)
        scale=np.float32(d**-0.5)
        op(self.attention_forward,b,self.ids,a["q"],a["k"],a["v"],a["p"],a["c"],T,D,scale)
        mm(a["c"],w["O"],a["h"],b,d,d)
        op(self.add_inplace,b*d,a["h"],a["last"])
        op(self.rms_forward,b,a["h"],w["G1"],a["n1"],a["r1"],D,EPS)
        mm(a["n1"],w["F1"],a["gate"],b,f,d)
        mm(a["n1"],w["F2"],a["up"],b,f,d)
        op(self.swiglu,b*f,a["gate"],a["up"],a["f"])
        mm(a["f"],w["F3"],a["residual"],b,d,f)
        op(self.add_inplace,b*d,a["residual"],a["n1"])
        op(self.rms_forward,b,a["residual"],w["G2"],a["n2"],a["r2"],D,EPS)
        mm(a["n2"],w["U"],a["z"],b,v,d)
        op(self.ce_gradient,b,a["z"],self.labels,a["dz"],B,V)
        mm(a["n2"],a["dz"],g["U"],d,v,b,transpose_a=True)
        mm(a["dz"],w["U"],a["dn2"],b,d,v,transpose_b=True)
        op(self.rms_scale_grad,d,a["residual"],a["r2"],a["dn2"],g["G2"],B,D)
        op(self.rms_backward,b,a["residual"],w["G2"],a["r2"],a["dn2"],a["dr"],D)
        mm(a["f"],a["dr"],g["F3"],f,d,b,transpose_a=True)
        mm(a["dr"],w["F3"],a["df"],b,f,d,transpose_b=True)
        op(self.swiglu_gradient,b*f,a["gate"],a["up"],a["df"],a["da"],a["du"])
        mm(a["n1"],a["da"],g["F1"],d,f,b,transpose_a=True)
        mm(a["n1"],a["du"],g["F2"],d,f,b,transpose_a=True)
        mm(a["da"],w["F1"],a["dn1"],b,d,f,transpose_b=True)
        mm(a["du"],w["F2"],a["dn1b"],b,d,f,transpose_b=True)
        op(self.add_inplace,b*d,a["dn1"],a["dn1b"])
        op(self.add_inplace,b*d,a["dn1"],a["dr"])
        op(self.rms_scale_grad,d,a["h"],a["r1"],a["dn1"],g["G1"],B,D)
        op(self.rms_backward,b,a["h"],w["G1"],a["r1"],a["dn1"],a["dh"],D)
        mm(a["c"],a["dh"],g["O"],d,d,b,transpose_a=True)
        mm(a["dh"],w["O"],a["dc"],b,d,d,transpose_b=True)
        op(self.attention_backward,b,a["q"],a["k"],a["v"],a["p"],a["dc"],a["dq"],a["dk"],a["dv"],T,D,scale)
        mm(a["last"],a["dq"],g["Q"],d,d,b,transpose_a=True)
        mm(a["x"],a["dk"],g["K"],d,d,bt,transpose_a=True)
        mm(a["x"],a["dv"],g["V"],d,d,bt,transpose_a=True)
        mm(a["dk"],w["K"],a["dx"],bt,d,d,transpose_b=True)
        mm(a["dv"],w["V"],a["dx2"],bt,d,d,transpose_b=True)
        op(self.add_inplace,bt*d,a["dx"],a["dx2"])
        mm(a["dq"],w["Q"],a["dl"],b,d,d,transpose_b=True)
        op(self.add_inplace,b*d,a["dl"],a["dh"])
        op(self.add_last,b*d,a["dx"],a["dl"],T,D)
        if self.embedding_grad=="scan":
            op(self.embedding_gradient,v*d,self.ids,a["dx"],g["E"],np.int32(bt),D)
        else:
            op(self.token_positions,v,self.ids,a["token_positions"],a["token_counts"],np.int32(bt))
            op(self.indexed_embedding_gradient,v*d,a["token_positions"],a["token_counts"],a["dx"],g["E"],np.int32(bt),D)
        op(self.position_gradient,t*d,a["dx"],g["P"],B,T,D)
        if self.optimizer=="adamw":
            self.optimizer_step+=1
            c1,c2=corrections(self.optimizer_step)
        for name in NAMES:
            size=int(np.prod(self.shapes[name]))
            if self.optimizer=="sgd":
                op(self.sgd,size,w[name],g[name],lr,np.int32(size))
            else:
                op(self.adamw_update,size,w[name],g[name],self.m[name],self.v2[name],
                   lr,BETA1,BETA2,c1,c2,EPSILON,decay_for(name,self.weight_decay),np.int32(size))

    def weights(self):
        return {name:self._read(self.w[name],self.shapes[name]) for name in NAMES}

    def reset_weights(self,w):
        for name in NAMES:
            a=w[name]
            if a.shape!=self.shapes[name] or a.dtype!=np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid reset weight {name}")
            self.cl.enqueue_copy(self.queue,self.w[name],np.ascontiguousarray(a),is_blocking=True)
