"""Read standard local unsharded Qwen2 safetensors without loading all FP32 weights.

Quantization streams rows to bound temporary host memory. Supports F32/F16/BF16.
No remote code execution, model downloading, or checkpoint modification.
"""
import json
from pathlib import Path
import struct
import numpy as np
from .opencl_lora import PackedWeight, quantize


class Checkpoint:
    def __init__(self,directory):
        self.path=Path(directory)/"model.safetensors"
        self.config=json.loads((Path(directory)/"config.json").read_text(encoding="utf-8"))
        with self.path.open("rb") as f:
            length=struct.unpack("<Q",f.read(8))[0]
            if not 2<=length<=32*1024**2:raise ValueError("Invalid safetensors header length")
            self.header=json.loads(f.read(length))
        self.offset=8+length
        size=self.path.stat().st_size-self.offset
        dt={"F32":4,"F16":2,"BF16":2}
        for name,info in self.header.items():
            if name=="__metadata__":continue
            if info["dtype"] not in dt:raise ValueError("Unsupported dtype: "+name)
            lo,hi=info["data_offsets"]; shape=info["shape"]
            if not shape or any(not isinstance(d,int) or d<=0 for d in shape):raise ValueError("Invalid shape: "+name)
            if not 0<=lo<=hi<=size or hi-lo!=int(np.prod(shape,dtype=np.int64))*dt[info["dtype"]]:
                raise ValueError("Invalid tensor offsets: "+name)
        self.raw=np.memmap(self.path,mode="r",dtype=np.uint8)

    def shape(self,name):
        return tuple(self.header[name]["shape"])

    def read(self,name,lo=None,hi=None):
        info=self.header[name]; dtype=info["dtype"]; shape=self.shape(name)
        dt={"F32":"<f4","F16":"<f2","BF16":"<u2"}[dtype]
        start,end=info["data_offsets"]
        source=np.frombuffer(self.raw,dtype=dt,count=int(np.prod(shape)),offset=self.offset+start).reshape(shape)
        if lo is not None:source=source[lo:hi]
        if dtype=="BF16":
            return (source.astype(np.uint32)<<np.uint32(16)).view(np.float32)
        return np.array(source,dtype=np.float32,order="C",copy=True)

    def packed(self,name,group=64,chunk_rows=256):
        rows,cols=self.shape(name)
        if cols%group or group%2:raise ValueError("Matrix rows must align to quantization groups")
        packed=np.empty(rows*cols//2,np.uint8);scales=np.empty(rows*cols//group,np.float32)
        for start in range(0,rows,chunk_rows):
            stop=min(start+chunk_rows,rows)
            q=quantize(self.read(name,start,stop),group)
            packed[start*cols//2:stop*cols//2]=q.packed
            scales[start*cols//group:stop*cols//group]=q.scales
        return PackedWeight((rows,cols),group,packed,scales)


def rows_of(weight,indices):
    """Decode selected rows without a full dequantized matrix allocation."""
    rows,cols=weight.shape; ids=np.asarray(indices,dtype=np.int64)
    if cols%weight.group or (ids<0).any() or (ids>=rows).any():raise ValueError("Invalid row selection")
    p=weight.packed.reshape(rows,cols//2)[ids]
    scale=weight.scales.reshape(rows,cols//weight.group)[ids]
    codes=np.empty(p.shape[:-1]+(cols,),np.uint8)
    codes[...,0::2]=p&15;codes[...,1::2]=p>>4
    decoded=(codes.astype(np.int8)-8).reshape(-1,cols//weight.group,weight.group)
    decoded=decoded*scale.reshape(-1,cols//weight.group,1)
    return decoded.reshape(ids.shape+(cols,)).astype(np.float32,copy=False)
