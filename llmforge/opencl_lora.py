"""Experimental frozen symmetric INT4 linear layer + FP32 LoRA training.

Weights are packed in row-major order, adjacent nibbles per byte; one FP32
scale per contiguous group. This is not NF4 / bitsandbytes QLoRA. Base weight
tiles are dequantized inside GEMM for forward and input-gradient operations.
No full FP32 base-weight buffer is allocated on the GPU.
"""
from dataclasses import dataclass
import numpy as np

from .opencl_backend import KERNEL_SOURCE, OpenCLLinearTrainer, _lr
from .opencl_optimizer import ADAMW_SOURCE, BETA1, BETA2, EPSILON, corrections

SOURCE = KERNEL_SOURCE + ADAMW_SOURCE + r"""
inline float unpack4(__global const uchar *packed,__global const float *scales,int idx,int group){
    uchar b=packed[idx/2];
    int nibble=(idx&1)?(b>>4):(b&15);
    return ((float)(nibble-8))*scales[idx/group];
}
__kernel void qgemm(__global const float *a,__global const uchar *packed,
    __global const float *scales,__global float *c,
    int m,int n,int k,int trans,int group){
    int col=get_global_id(0),row=get_global_id(1);
    int lx=get_local_id(0),ly=get_local_id(1);
    __local float at[TILE][TILE];
    __local float bt[TILE][TILE];
    float sum=0;
    for(int start=0;start<k;start+=TILE){
        int ak=start+lx,bk=start+ly;
        at[ly][lx]=(row<m && ak<k)?a[row*k+ak]:0.0f;
        int idx=trans?col*k+bk:bk*n+col;
        bt[ly][lx]=(col<n && bk<k)?unpack4(packed,scales,idx,group):0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for(int j=0;j<TILE;j++)sum+=at[ly][j]*bt[j][lx];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(row<m && col<n)c[row*n+col]=sum;
}
__kernel void axpy(__global float *x,__global const float *y,float scale,int n){
    int i=get_global_id(0);if(i<n)x[i]+=scale*y[i];
}
__kernel void mul_scalar(__global float *x,float scale,int n){
    int i=get_global_id(0);if(i<n)x[i]*=scale;
}
"""


@dataclass(frozen=True)
class PackedWeight:
    shape: tuple
    group: int
    packed: np.ndarray
    scales: np.ndarray

    @property
    def nbytes(self):
        return self.packed.nbytes+self.scales.nbytes

    def dequantize(self):
        n=int(np.prod(self.shape))
        codes=np.empty(self.packed.size*2,dtype=np.uint8)
        codes[0::2]=self.packed&15
        codes[1::2]=self.packed>>4
        signed=codes.astype(np.int8)-8
        values=signed.reshape(-1,self.group)*self.scales[:,None]
        return np.ascontiguousarray(values.ravel()[:n].reshape(self.shape),dtype=np.float32)


def quantize(weight,group=64):
    w=np.ascontiguousarray(weight,dtype=np.float32)
    if w.ndim!=2 or not w.size or w.size>np.iinfo(np.int32).max or not np.isfinite(w).all():
        raise ValueError("Expected finite nonempty 2D weight with 32-bit indexing")
    if group<2 or group%2 or group>1024:
        raise ValueError("group must be even and 2..1024")
    count=(w.size+group-1)//group
    padded=np.zeros(count*group,np.float32)
    padded[:w.size]=w.ravel()
    blocks=padded.reshape(count,group)
    scales=np.max(np.abs(blocks),axis=1)/np.float32(7)
    scales=np.where(scales>0,scales,np.float32(1))
    codes=(np.clip(np.rint(blocks/scales[:,None]),-7,7).astype(np.int8)+8).astype(np.uint8).ravel()
    packed=codes[0::2] | (codes[1::2]<<4)
    return PackedWeight(w.shape,group,np.ascontiguousarray(packed),np.ascontiguousarray(scales,np.float32))


def reference(x,target,w,a,b,scale):
    """MSE forward and backward with frozen dequantized weights."""
    xa=x@a
    pred=x@w+scale*(xa@b)
    dy=(pred-target)*np.float32(2/pred.size)
    dh=dy@b.T
    return {"xa":xa,"pred":pred,"dy":dy,"dA":scale*(x.T@dh),
            "dB":scale*(xa.T@dy),"dx":dy@w.T+scale*(dh@a.T)}


class OpenCLLoRALinear:
    """Prototype fixed-batch training layer, packed frozen base, AdamW adapters.

    A and B weights, gradients and optimizer moments stay in FP32. The input
    gradient includes the base contribution, needed for stacked layers.
    """
    _matmul=OpenCLLinearTrainer._matmul
    _read=OpenCLLinearTrainer._read
    finish=OpenCLLinearTrainer.finish

    def __init__(self,device,x,target,weight,a,b,alpha=16,tile=16):
        import pyopencl as cl
        x,target,a,b=(np.ascontiguousarray(z,np.float32) for z in (x,target,a,b))
        if any(z.ndim!=2 or not z.size or not np.isfinite(z).all() for z in (x,target,a,b)):
            raise ValueError("Expected finite matrices")
        m,k=x.shape; rank=a.shape[1]; n=target.shape[1]
        if (weight.shape!=(k,n) or a.shape!=(k,rank) or b.shape!=(rank,n)
                or target.shape!=(m,n) or not np.isfinite(alpha) or alpha<=0):
            raise ValueError("Incompatible dimensions or alpha")
        if (tile not in (8,16) or tile*tile>device.max_work_group_size
                or min(device.max_work_item_sizes[:2])<tile or 2*tile*tile*4>device.local_mem_size):
            raise ValueError("Unsupported tile")
        if weight.group<2 or weight.group%2 or weight.group>1024:
            raise ValueError("Invalid packed group size")
        count=(k*n+weight.group-1)//weight.group
        if (weight.packed.dtype!=np.uint8
                or weight.packed.shape!=(count*weight.group//2,)
                or weight.scales.dtype!=np.float32 or weight.scales.shape!=(count,)
                or not np.isfinite(weight.scales).all() or (weight.scales<=0).any()):
            raise ValueError("Invalid packed weight")
        if max(m*k,m*n,m*rank,k*rank,rank*n,k*n)>np.iinfo(np.int32).max:
            raise ValueError("32-bit index overflow")
        self.cl=cl;self.tile=tile;self.m,self.k,self.n,self.rank=m,k,n,rank
        self.group=weight.group; self.scale=np.float32(alpha/rank);self.t=0
        self.context=cl.Context([device]);self.queue=cl.CommandQueue(self.context)
        self.program=cl.Program(self.context,SOURCE).build(options=[f"-DTILE={tile}"])
        for name in ("gemm","qgemm","axpy","mul_scalar","mse_grad","adamw_update"):
            setattr(self,name,cl.Kernel(self.program,name))
        mf=cl.mem_flags;self.buffer_bytes=0
        def upload(z,readonly=False):
            self.buffer_bytes+=z.nbytes
            return cl.Buffer(self.context,(mf.READ_ONLY if readonly else mf.READ_WRITE)|mf.COPY_HOST_PTR,hostbuf=z)
        def alloc(size):
            self.buffer_bytes+=size*4
            return cl.Buffer(self.context,mf.READ_WRITE,size*4)
        self.packed=upload(weight.packed,True);self.scales=upload(weight.scales,True)
        self.x=upload(x,True);self.target=upload(target,True)
        self.w={"A":upload(a),"B":upload(b)}
        self.shapes={"A":a.shape,"B":b.shape}
        self.grad={name:alloc(int(np.prod(shape))) for name,shape in self.shapes.items()}
        self.mom1={name:upload(np.zeros(shape,np.float32)) for name,shape in self.shapes.items()}
        self.mom2={name:upload(np.zeros(shape,np.float32)) for name,shape in self.shapes.items()}
        self.work={name:alloc(size) for name,size in {
            "xa":m*rank,"pred":m*n,"delta":m*n,"dy":m*n,
            "dh":m*rank,"dx":m*k,"dx_adapter":m*k}.items()}
        self.finish()

    def _quant_mm(self,x,out,m,n,k,trans=False):
        tile=self.tile; pad=lambda v:((v+tile-1)//tile)*tile
        self.qgemm(self.queue,(pad(n),pad(m)),(tile,tile),x,self.packed,self.scales,out,
                   *map(np.int32,(m,n,k,trans,self.group)))

    def step(self,lr):
        lr=_lr(lr);m,k,n,r=self.m,self.k,self.n,self.rank
        p=self.work;a,b=self.w["A"],self.w["B"];g=self.grad;mm=self._matmul
        def op(kernel,size,*args):
            kernel(self.queue,(size,),None,*args,np.int32(size))
        self._quant_mm(self.x,p["pred"],m,n,k)
        mm(self.x,a,p["xa"],m,r,k)
        mm(p["xa"],b,p["delta"],m,n,r)
        op(self.axpy,m*n,p["pred"],p["delta"],self.scale)
        op(self.mse_grad,m*n,p["pred"],self.target,p["dy"])
        # Calculate every gradient from pre-update adapters.
        mm(p["xa"],p["dy"],g["B"],r,n,m,transpose_a=True)
        mm(p["dy"],b,p["dh"],m,r,n,transpose_b=True)
        mm(self.x,p["dh"],g["A"],k,r,m,transpose_a=True)
        op(self.mul_scalar,k*r,g["A"],self.scale)
        op(self.mul_scalar,r*n,g["B"],self.scale)
        self._quant_mm(p["dy"],p["dx"],m,k,n,trans=True)
        mm(p["dh"],a,p["dx_adapter"],m,k,r,transpose_b=True)
        op(self.axpy,m*k,p["dx"],p["dx_adapter"],self.scale)
        self.t+=1;c1,c2=corrections(self.t)
        for name,shape in self.shapes.items():
            size=int(np.prod(shape))
            op(self.adamw_update,size,self.w[name],g[name],self.mom1[name],self.mom2[name],
               lr,BETA1,BETA2,c1,c2,EPSILON,np.float32(.01))

    def snapshot(self,group):
        return {name:self._read(buf,self.shapes[name]) for name,buf in group.items()}
