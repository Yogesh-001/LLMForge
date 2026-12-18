"""Trainable single-head, single-layer causal attention token model.

Only the final position's query is computed. With one attention layer and
last-position supervision this is mathematically the needed causal output;
no future tokens exist in the input. Learned token/position embeddings,
Q/K/V projections, scaled dot-product attention, residual output projection
and cross-entropy. No FFN or normalization yet: an attention-only decoder,
not a full Transformer. FP32, manual gradients, fixed batches, SGD.
"""
import numpy as np
from .opencl_token import TOKEN_SOURCE
from .opencl_backend import OpenCLLinearTrainer, _lr

ATTENTION_SOURCE = TOKEN_SOURCE + r"""
__kernel void embed(__global const int *ids, __global const float *e,
                    __global const float *p, __global float *x, int t, int d) {
    int i = get_global_id(0), token = i / d, dim = i % d;
    x[i] = e[ids[token]*d+dim] + p[(token%t)*d+dim];
}
__kernel void last_position(__global const float *x, __global float *last, int t, int d) {
    int i = get_global_id(0), b = i/d, dim = i%d;
    last[i] = x[(b*t+t-1)*d+dim];
}
__kernel void attention_forward(__global const int *ids, __global const float *q,
    __global const float *k, __global const float *v, __global float *p,
    __global float *out, int t, int d, float scale) {
    int b = get_global_id(0);
    float mx = -INFINITY;
    for (int j=0; j<t; ++j) {
        float score = 0.0f;
        for (int i=0; i<d; ++i) score += q[b*d+i]*k[(b*t+j)*d+i];
        score = ids[b*t+j] == 0 ? -INFINITY : score*scale;
        p[b*t+j] = score; mx = fmax(mx, score);
    }
    float den = 0.0f;
    for (int j=0; j<t; ++j) { float a = exp(p[b*t+j]-mx); p[b*t+j]=a; den+=a; }
    for (int j=0; j<t; ++j) p[b*t+j] /= den;
    for (int i=0; i<d; ++i) {
        float c=0.0f;
        for (int j=0; j<t; ++j) c += p[b*t+j]*v[(b*t+j)*d+i];
        out[b*d+i]=c;
    }
}
__kernel void attention_backward(__global const float *q, __global const float *k,
    __global const float *v, __global const float *p, __global const float *dc,
    __global float *dq, __global float *dk, __global float *dv,
    int t, int d, float scale) {
    int b=get_global_id(0);
    float mean=0.0f;
    for(int j=0;j<t;++j) {
        float dp=0.0f;
        for(int i=0;i<d;++i) dp+=dc[b*d+i]*v[(b*t+j)*d+i];
        mean+=p[b*t+j]*dp;
    }
    for(int i=0;i<d;++i) dq[b*d+i]=0.0f;
    for(int j=0;j<t;++j) {
        float dp=0.0f;
        for(int i=0;i<d;++i) dp+=dc[b*d+i]*v[(b*t+j)*d+i];
        float ds=p[b*t+j]*(dp-mean)*scale;
        for(int i=0;i<d;++i) {
            dk[(b*t+j)*d+i]=ds*q[b*d+i];
            dv[(b*t+j)*d+i]=p[b*t+j]*dc[b*d+i];
            dq[b*d+i]+=ds*k[(b*t+j)*d+i];
        }
    }
}
__kernel void add_inplace(__global float *a, __global const float *b) {
    int i=get_global_id(0); a[i]+=b[i];
}
__kernel void add_last(__global float *dx, __global const float *last, int t, int d) {
    int i=get_global_id(0), b=i/d, dim=i%d;
    dx[(b*t+t-1)*d+dim]+=last[i];
}
__kernel void embedding_gradient(__global const int *ids, __global const float *dx,
    __global float *de, int bt, int d) {
    int i=get_global_id(0), token=i/d, dim=i%d;
    float sum=0.0f;
    for(int j=0;j<bt;++j) if(ids[j]==token) sum+=dx[j*d+dim];
    de[i]=sum;
}
__kernel void position_gradient(__global const float *dx, __global float *dp,
    int batch, int t, int d) {
    int i=get_global_id(0), pos=i/d, dim=i%d;
    float sum=0.0f;
    for(int b=0;b<batch;++b) sum+=dx[(b*t+pos)*d+dim];
    dp[i]=sum;
}
"""

NAMES = ("E", "P", "Q", "K", "V", "O", "U")


def init_weights(vocab, context, width, seed=42):
    if min(vocab, context, width) < 2:
        raise ValueError("Dimensions must be at least 2")
    rng = np.random.default_rng(seed)
    shapes = [(vocab,width), (context,width)] + [(width,width)]*4 + [(width,vocab)]
    return {name: rng.normal(scale=0.1, size=shape).astype(np.float32)
            for name,shape in zip(NAMES,shapes)}


def _validate(ids, labels, w):
    ids, labels = np.asarray(ids), np.asarray(labels)
    if ids.ndim != 2 or not ids.size or labels.shape != (ids.shape[0],):
        raise ValueError("Expected IDs [batch, context] and labels [batch]")
    if ids.dtype.kind not in "iu" or labels.dtype.kind not in "iu":
        raise ValueError("Token IDs and labels must be integer arrays")
    v,d = w["E"].shape
    t = ids.shape[1]
    expected = [(v,d),(t,d)]+[(d,d)]*4+[(d,v)]
    for name,shape in zip(NAMES,expected):
        a = w[name]
        if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid weight {name}")
    if (ids.min()<0 or ids.max()>=v or labels.min()<0 or labels.max()>=v
            or (ids[:,-1]==0).any()):
        raise ValueError("Token ID out of vocabulary or last token is padding")
    return np.ascontiguousarray(ids,np.int32), np.ascontiguousarray(labels,np.int32)


def attention_features(ids,w):
    b,t = ids.shape
    d = w["E"].shape[1]
    x = w["E"][ids] + w["P"][None,:,:]
    last = x[:,-1,:]
    q = last @ w["Q"]
    k = x @ w["K"]
    v = x @ w["V"]
    scale = np.float32(d**-0.5)
    scores = (k*q[:,None,:]).sum(-1)*scale
    scores = np.where(ids!=0,scores,-np.inf)
    p = np.exp(scores-scores.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    c = (p[:,:,None]*v).sum(1)
    h = c@w["O"]+last
    return x,last,q,k,v,p,c,h


def forward(ids,w):
    cache=attention_features(ids,w)
    return cache[-1]@w["U"],cache


def objective(ids,labels,w):
    z,_=forward(ids,w)
    shifted=z-z.max(1,keepdims=True)
    loss=np.log(np.exp(shifted).sum(1))-shifted[np.arange(len(ids)),labels]
    return {"loss":float(loss.mean()),"accuracy":float((z.argmax(1)==labels).mean()),"examples":len(ids)}


def gradients(ids,labels,w):
    z,(x,last,q,k,v,p,c,h)=forward(ids,w)
    b,t,d = x.shape
    dz=np.exp(z-z.max(1,keepdims=True))
    dz/=dz.sum(1,keepdims=True)
    dz[np.arange(b),labels]-=1
    dz/=np.float32(b)
    g={"U":h.T@dz}
    dh=dz@w["U"].T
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
    g["E"]=np.zeros_like(w["E"])
    np.add.at(g["E"],ids,dx)
    g["P"]=dx.sum(0)
    return g


def numpy_step(ids,labels,w,lr):
    g=gradients(ids,labels,w)
    return {name:w[name]-np.float32(lr)*g[name] for name in NAMES}


class OpenCLAttentionTrainer:
    """All intermediate activations, gradients and updates remain on device."""
    _matmul=OpenCLLinearTrainer._matmul
    _read=OpenCLLinearTrainer._read
    finish=OpenCLLinearTrainer.finish

    def __init__(self,device,ids,labels,w,tile=16,kernel_source=ATTENTION_SOURCE):
        import pyopencl as cl
        ids,labels=_validate(ids,labels,w)
        if (tile not in (8,16) or tile*tile>device.max_work_group_size
                or min(device.max_work_item_sizes[:2])<tile or 2*tile*tile*4>device.local_mem_size):
            raise ValueError("Unsupported tile")
        self.cl,self.tile=cl,tile
        self.b,self.t=ids.shape
        self.v,self.d=w["E"].shape
        self.shapes={name:w[name].shape for name in NAMES}
        self.context=cl.Context([device])
        self.queue=cl.CommandQueue(self.context)
        self.program=cl.Program(self.context,kernel_source).build(options=[f"-DTILE={tile}"])
        for name in ("gemm","ce_gradient","sgd","embed","last_position","attention_forward",
                     "attention_backward","add_inplace","add_last","embedding_gradient","position_gradient"):
            setattr(self,name,cl.Kernel(self.program,name))
        mf=cl.mem_flags
        def upload(a,writable=False):
            return cl.Buffer(self.context,(mf.READ_WRITE if writable else mf.READ_ONLY)|mf.COPY_HOST_PTR,
                             hostbuf=np.ascontiguousarray(a))
        def alloc(size):
            return cl.Buffer(self.context,mf.READ_WRITE,size*4)
        self.ids,self.labels=upload(ids),upload(labels)
        self.w={name:upload(w[name],True) for name in NAMES}
        self.g={name:alloc(w[name].size) for name in NAMES}
        b,t,d,v=self.b,self.t,self.d,self.v
        self.buf={name:alloc(size) for name,size in {
            "x":b*t*d,"last":b*d,"q":b*d,"k":b*t*d,"v":b*t*d,"p":b*t,
            "c":b*d,"h":b*d,"z":b*v,"dz":b*v,"dh":b*d,"dc":b*d,
            "dq":b*d,"dk":b*t*d,"dv":b*t*d,"dx":b*t*d,"dx2":b*t*d,"dl":b*d}.items()}

    def step(self,lr):
        lr=_lr(lr)
        b,t,d,v=self.b,self.t,self.d,self.v
        B,T,D,V=map(np.int32,(b,t,d,v))
        bt=b*t
        a,w,g=self.buf,self.w,self.g
        q=self.queue
        def op(kernel,size,*args):
            kernel(q,(size,),None,*args)
        op(self.embed,bt*d,self.ids,w["E"],w["P"],a["x"],T,D)
        op(self.last_position,b*d,a["x"],a["last"],T,D)
        self._matmul(a["last"],w["Q"],a["q"],b,d,d)
        self._matmul(a["x"],w["K"],a["k"],bt,d,d)
        self._matmul(a["x"],w["V"],a["v"],bt,d,d)
        scale=np.float32(d**-0.5)
        op(self.attention_forward,b,self.ids,a["q"],a["k"],a["v"],a["p"],a["c"],T,D,scale)
        self._matmul(a["c"],w["O"],a["h"],b,d,d)
        op(self.add_inplace,b*d,a["h"],a["last"])
        self._matmul(a["h"],w["U"],a["z"],b,v,d)
        op(self.ce_gradient,b,a["z"],self.labels,a["dz"],B,V)
        self._matmul(a["h"],a["dz"],g["U"],d,v,b,transpose_a=True)
        self._matmul(a["dz"],w["U"],a["dh"],b,d,v,transpose_b=True)
        self._matmul(a["c"],a["dh"],g["O"],d,d,b,transpose_a=True)
        self._matmul(a["dh"],w["O"],a["dc"],b,d,d,transpose_b=True)
        op(self.attention_backward,b,a["q"],a["k"],a["v"],a["p"],a["dc"],a["dq"],a["dk"],a["dv"],T,D,scale)
        self._matmul(a["last"],a["dq"],g["Q"],d,d,b,transpose_a=True)
        self._matmul(a["x"],a["dk"],g["K"],d,d,bt,transpose_a=True)
        self._matmul(a["x"],a["dv"],g["V"],d,d,bt,transpose_a=True)
        self._matmul(a["dk"],w["K"],a["dx"],bt,d,d,transpose_b=True)
        self._matmul(a["dv"],w["V"],a["dx2"],bt,d,d,transpose_b=True)
        op(self.add_inplace,bt*d,a["dx"],a["dx2"])
        self._matmul(a["dq"],w["Q"],a["dl"],b,d,d,transpose_b=True)
        op(self.add_inplace,b*d,a["dl"],a["dh"])
        op(self.add_last,b*d,a["dx"],a["dl"],T,D)
        op(self.embedding_gradient,v*d,self.ids,a["dx"],g["E"],np.int32(bt),D)
        op(self.position_gradient,t*d,a["dx"],g["P"],B,T,D)
        for name in NAMES:
            size=int(np.prod(self.shapes[name]))
            op(self.sgd,size,w[name],g[name],lr,np.int32(size))

    def weights(self):
        return {name:self._read(self.w[name],self.shapes[name]) for name in NAMES}

    def reset_weights(self,w):
        for name in NAMES:
            a=w[name]
            if a.shape!=self.shapes[name] or a.dtype!=np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid reset weight {name}")
            self.cl.enqueue_copy(self.queue,self.w[name],np.ascontiguousarray(a),is_blocking=True)
