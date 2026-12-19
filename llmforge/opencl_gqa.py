"""Qwen-style causal grouped-query attention with rotary positions.

FP32 kernels for forward and backward; separate Q/K/V projections are supplied
by the caller. Dense equal-length batches, no padding or KV cache. The caller
may supply a shared OpenCL context and in-order queue to compose layers.
"""
import numpy as np

SOURCE=r"""
__kernel void rope_apply(__global const float *x,__global const float *cos_,
    __global const float *sin_,__global float *out,int t,int h,int d,int inverse){
    int i=get_global_id(0),dim=i%d,pos=(i/(h*d))%t,half_d=d/2;
    int other=i-dim+(dim+half_d)%d;
    float sign=dim<half_d?-1.0f:1.0f;
    if(inverse)sign=-sign;
    out[i]=x[i]*cos_[pos*d+dim]+sign*x[other]*sin_[pos*d+dim];
}
__kernel void gqa_prob(__global const float *q,__global const float *k,
    __global float *p,int t,int hq,int hk,int d,float scale){
    int r=get_global_id(0),head=r%hq,token=r/hq,pos=token%t,batch=token/t;
    int kh=head/(hq/hk);float mx=-INFINITY;
    for(int j=0;j<=pos;j++){
        float s=0;int ki=((batch*t+j)*hk+kh)*d;
        for(int z=0;z<d;z++)s+=q[r*d+z]*k[ki+z];
        s*=scale;p[r*t+j]=s;mx=fmax(mx,s);
    }
    float den=0;
    for(int j=0;j<=pos;j++){float s=exp(p[r*t+j]-mx);p[r*t+j]=s;den+=s;}
    for(int j=0;j<t;j++)p[r*t+j]=j<=pos?p[r*t+j]/den:0.0f;
}
__kernel void gqa_context(__global const float *p,__global const float *v,
    __global float *out,int t,int hq,int hk,int d){
    int i=get_global_id(0),r=i/d,z=i%d,head=r%hq,token=r/hq,pos=token%t,batch=token/t;
    int kh=head/(hq/hk);float s=0;
    for(int j=0;j<=pos;j++)s+=p[r*t+j]*v[((batch*t+j)*hk+kh)*d+z];
    out[i]=s;
}
__kernel void gqa_ds(__global const float *p,__global const float *v,
    __global const float *dc,__global float *ds,int t,int hq,int hk,int d,float scale){
    int r=get_global_id(0),head=r%hq,token=r/hq,pos=token%t,batch=token/t;
    int kh=head/(hq/hk);float mean=0;
    for(int j=0;j<=pos;j++){
        float s=0;int vi=((batch*t+j)*hk+kh)*d;
        for(int z=0;z<d;z++)s+=dc[r*d+z]*v[vi+z];
        ds[r*t+j]=s;mean+=p[r*t+j]*s;
    }
    for(int j=0;j<t;j++)ds[r*t+j]=j<=pos?p[r*t+j]*(ds[r*t+j]-mean)*scale:0.0f;
}
__kernel void gqa_dq(__global const float *ds,__global const float *k,
    __global float *dq,int t,int hq,int hk,int d){
    int i=get_global_id(0),r=i/d,z=i%d,head=r%hq,token=r/hq,pos=token%t,batch=token/t;
    int kh=head/(hq/hk);float s=0;
    for(int j=0;j<=pos;j++)s+=ds[r*t+j]*k[((batch*t+j)*hk+kh)*d+z];
    dq[i]=s;
}
__kernel void gqa_dkv(__global const float *p,__global const float *ds,
    __global const float *q,__global const float *dc,__global float *dk,__global float *dv,
    int t,int hq,int hk,int d){
    int i=get_global_id(0),r=i/d,z=i%d,head=r%hk,token=r/hk,pos=token%t,batch=token/t;
    int group=hq/hk;float a=0,b=0;
    for(int h=head*group;h<(head+1)*group;h++){
        for(int j=pos;j<t;j++){
            int row=(batch*t+j)*hq+h;
            a+=ds[row*t+pos]*q[row*d+z];b+=p[row*t+pos]*dc[row*d+z];
        }
    }
    dk[i]=a;dv[i]=b;
}
"""


def rotary_tables(t,d,theta=1e6):
    if t<1 or d<2 or d%2 or not np.isfinite(theta) or theta<=0:
        raise ValueError("Invalid RoPE dimensions/theta")
    inv=np.float32(theta)**(-np.arange(0,d,2,dtype=np.float32)/np.float32(d))
    freq=np.arange(t,dtype=np.float32)[:,None]*inv[None,:]
    angle=np.concatenate((freq,freq),axis=-1)
    return np.ascontiguousarray(np.cos(angle)),np.ascontiguousarray(np.sin(angle))


def rotate(x,cos,sin,inverse=False):
    half=x.shape[-1]//2
    other=np.concatenate((-x[...,half:],x[...,:half]),axis=-1)
    return x*cos[None,:,None,:]+(-1 if inverse else 1)*other*sin[None,:,None,:]


def reference(q,k,v,dc=None,theta=1e6):
    """Arrays [batch, tokens, heads, head_dim]; optional context cotangent."""
    if q.ndim!=4 or k.ndim!=4 or k.shape!=v.shape:
        raise ValueError("Invalid Q/K/V shapes")
    b,t,hq,d=q.shape;hk=k.shape[2]
    if k.shape[:2]!=(b,t) or k.shape[3]!=d or hq%hk:
        raise ValueError("Incompatible Q/K/V or head grouping")
    cos,sin=rotary_tables(t,d,theta); qr=rotate(q,cos,sin);kr=rotate(k,cos,sin)
    group=hq//hk; kx=np.repeat(kr,group,axis=2);vx=np.repeat(v,group,axis=2)
    scale=np.float32(d**-.5)
    scores=np.einsum("bthd,bshd->bhts",qr,kx)*scale
    scores=np.where(np.tril(np.ones((t,t),bool)),scores,-np.inf)
    p=np.exp(scores-scores.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
    out=np.einsum("bhts,bshd->bthd",p,vx)
    if dc is None:return out
    dp=np.einsum("bthd,bshd->bhts",dc,vx)
    ds=p*(dp-(p*dp).sum(-1,keepdims=True))*scale
    dqr=np.einsum("bhts,bshd->bthd",ds,kx)
    dkr=np.einsum("bhts,bthd->bshd",ds,qr).reshape(b,t,hk,group,d).sum(3)
    dv=np.einsum("bhts,bthd->bshd",p,dc).reshape(b,t,hk,group,d).sum(3)
    return out,rotate(dqr,cos,sin,True),rotate(dkr,cos,sin,True),dv


class OpenCLGQA:
    """Composable dense causal attention; caller owns Q/K/V/out/dQ/dK/dV.

    Input/output buffers are contiguous FP32 [B,T,H,D]. Forward must precede
    backward; V and the cached forward state must not change in between.
    No host tensor copies during forward/backward (RoPE tables uploaded once).
    """
    def __init__(self,device,b,t,hq,hk,d,theta=1e6,context=None,queue=None):
        import pyopencl as cl
        if min(b,t,hq,hk,d)<1 or d%2 or hq%hk:
            raise ValueError("Invalid dimensions")
        if max(b*t*hq*d,b*t*hq*t)>np.iinfo(np.int32).max:
            raise ValueError("32-bit index limit")
        if (context is None)!=(queue is None):
            raise ValueError("Supply both context and queue or neither")
        self.cl=cl;self.ctx=context if context is not None else cl.Context([device])
        self.q=queue if queue is not None else cl.CommandQueue(self.ctx)
        if self.q.context!=self.ctx or self.q.device!=device or self.q.properties&cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
            raise ValueError("Expected matching in-order queue")
        self.b,self.t,self.hq,self.hk,self.d=b,t,hq,hk,d
        self.qcount=b*t*hq*d;self.kcount=b*t*hk*d;self.rows=b*t*hq
        self.params=tuple(map(np.int32,(t,hq,hk,d)));self.scale=np.float32(d**-.5)
        program=cl.Program(self.ctx,SOURCE).build();self.program=program
        self.kernels={name:cl.Kernel(program,name) for name in
                      ("rope_apply","gqa_prob","gqa_context","gqa_ds","gqa_dq","gqa_dkv")}
        mf=cl.mem_flags
        cos,sin=rotary_tables(t,d,theta)
        self.cos=cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=cos)
        self.sin=cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=sin)
        self.scratch_bytes=cos.nbytes+sin.nbytes
        def alloc(count):
            self.scratch_bytes+=count*4
            return cl.Buffer(self.ctx,mf.READ_WRITE,count*4)
        self.qr=alloc(self.qcount);self.kr=alloc(self.kcount)
        self.p=alloc(self.rows*t);self.ds=alloc(self.rows*t)
        self.dqr=alloc(self.qcount);self.dkr=alloc(self.kcount)
        self.value=None

    def _op(self,name,count,*args):
        self.kernels[name](self.q,(count,),None,*args)

    def _rope(self,x,out,heads,count,inverse=False):
        self._op("rope_apply",count,x,self.cos,self.sin,out,
                 *map(np.int32,(self.t,heads,self.d,int(inverse))))

    def forward(self,q,k,v,out):
        self._rope(q,self.qr,self.hq,self.qcount)
        self._rope(k,self.kr,self.hk,self.kcount)
        self._op("gqa_prob",self.rows,self.qr,self.kr,self.p,*self.params,self.scale)
        self._op("gqa_context",self.qcount,self.p,v,out,*self.params)
        self.value=v

    def backward(self,dc,dq,dk,dv):
        if self.value is None:raise RuntimeError("Call forward before backward")
        self._op("gqa_ds",self.rows,self.p,self.value,dc,self.ds,*self.params,self.scale)
        self._op("gqa_dq",self.qcount,self.ds,self.kr,self.dqr,*self.params)
        self._op("gqa_dkv",self.kcount,self.p,self.ds,self.qr,dc,self.dkr,dv,*self.params)
        self._rope(self.dqr,dq,self.hq,self.qcount,True)
        self._rope(self.dkr,dk,self.hk,self.kcount,True)
