"""FP32 AdamW reference and OpenCL kernel; decoupled weight decay."""
import numpy as np
from .opencl_backend import _lr

BETA1 = np.float32(.9)
BETA2 = np.float32(.999)
EPSILON = np.float32(1e-8)
# Exclude RMSNorm scales from weight decay.

ADAMW_SOURCE = r"""
__kernel void adamw_update(__global float *w, __global const float *g,
    __global float *m, __global float *v, float lr, float b1, float b2,
    float correction1, float correction2, float eps, float decay, int n) {
    int i=get_global_id(0);
    if(i>=n)return;
    float grad=g[i];
    float mt=b1*m[i]+(1.0f-b1)*grad;
    float vt=b2*v[i]+(1.0f-b2)*grad*grad;
    m[i]=mt; v[i]=vt;
    w[i]=w[i]*(1.0f-lr*decay)-lr*(mt/correction1)/(sqrt(vt/correction2)+eps);
}
"""


def corrections(step):
    if step<1:raise ValueError("AdamW step must be positive")
    return np.float32(1-float(BETA1)**step),np.float32(1-float(BETA2)**step)


def decay_for(name, decay):
    return np.float32(0 if name in ("G1","G2") else decay)


def valid_decay(value):
    value=np.float32(value)
    if not np.isfinite(value) or value<0:raise ValueError("Invalid weight decay")
    return value


class AdamW:
    """Reference optimizer, with persistent moment arrays and bias correction."""
    def __init__(self,weights,weight_decay=.01):
        self.m={k:np.zeros_like(a) for k,a in weights.items()}
        self.v={k:np.zeros_like(a) for k,a in weights.items()}
        self.weight_decay=valid_decay(weight_decay)
        self.t=0

    def step(self,weights,grads,lr):
        lr=_lr(lr)
        self.t+=1
        c1,c2=corrections(self.t)
        result={}
        for k,a in weights.items():
            g=grads[k]
            m=self.m[k]=BETA1*self.m[k]+(np.float32(1)-BETA1)*g
            v=self.v[k]=BETA2*self.v[k]+(np.float32(1)-BETA2)*g*g
            result[k]=a*(np.float32(1)-lr*decay_for(k,self.weight_decay))-lr*(m/c1)/(np.sqrt(v/c2)+EPSILON)
        return result
