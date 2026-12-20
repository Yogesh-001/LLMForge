"""Standalone NumPy inference for LLMForge-Intent checkpoints."""
import argparse
import json
import re
from pathlib import Path
import numpy as np


def tokenize(texts, config):
    lookup={t:i for i,t in enumerate(config["vocabulary"])}
    context=config["context"]
    x=np.zeros((len(texts),context),np.int32)
    for i,text in enumerate(texts):
        tokens=re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text.lower())
        ids=[lookup.get(t,1) for t in tokens[:context-1]]
        x[i,:len(ids)]=ids
        x[i,-1]=2
    return x


def logits(ids,w):
    d=w["E"].shape[1]
    x=w["E"][ids]+w["P"][None,:,:]
    last=x[:,-1,:]
    q=last@w["Q"]; k=x@w["K"]; v=x@w["V"]
    scores=(k*q[:,None,:]).sum(-1)*np.float32(d**-0.5)
    scores=np.where(ids!=0,scores,-np.inf)
    p=np.exp(scores-scores.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    h=(p[:,:,None]*v).sum(1)@w["O"]+last
    def rms(a,g):
        inv=np.float32(1)/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+np.float32(1e-5))
        return a*inv*g
    n1=rms(h,w["G1"])
    gate=n1@w["F1"]; up=n1@w["F2"]
    sig=np.float32(.5)*(np.float32(1)+np.tanh(gate*np.float32(.5)))
    f=gate*sig*up
    return rms(f@w["F3"]+n1,w["G2"])@w["U"]


class IntentModel:
    def __init__(self,config,weights):
        if config["architecture"]!="one-block-single-head-postnorm":raise ValueError("Invalid architecture")
        vocab=config["vocabulary"]
        if vocab[:3]!=["<pad>","<unk>","<route>"] or len(set(vocab))!=len(vocab):
            raise ValueError("Invalid vocabulary")
        self.config=config
        self.weights=weights
        self.mapping=dict(zip(config["label_ids"],config["labels"],strict=True))
        if (not self.mapping or len(self.mapping)!=len(config["labels"]) or
            any(not 3<=i<len(vocab) or vocab[i]!=f"<intent:{label}>" for i,label in self.mapping.items())):
            raise ValueError("Invalid label mapping")
        v,d,t,f=len(vocab),config["width"],config["context"],config["ffn_width"]
        shapes={"E":(v,d),"P":(t,d),"Q":(d,d),"K":(d,d),"V":(d,d),"O":(d,d),
                "U":(d,v),"G1":(1,d),"G2":(1,d),"F1":(d,f),"F2":(d,f),"F3":(f,d)}
        if set(weights)!=set(shapes):raise ValueError("Invalid tensor names")
        for k,shape in shapes.items():
            a=weights[k]
            if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid tensor {k}")

    @classmethod
    def from_directory(cls,directory):
        from safetensors.numpy import load_file
        directory=Path(directory)
        cfg=json.loads((directory/"config.json").read_text(encoding="utf-8"))
        return cls(cfg,load_file(str(directory/"model.safetensors")))

    def predict(self,text,top_k=3):
        if not isinstance(text,str) or not text.strip():raise ValueError("Provide nonempty text")
        z=logits(tokenize([text],self.config),self.weights)[0]
        prob=np.exp(z-z.max()); prob/=prob.sum()
        best=int(z.argmax())
        top=sorted(self.mapping,key=lambda i:float(prob[i]),reverse=True)[:max(1,top_k)]
        return {"label":self.mapping.get(best),"token":self.config["vocabulary"][best],
                "score":float(prob[best]),
                "top_intents":[{"label":self.mapping[i],"score":float(prob[i])} for i in top]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("text",nargs="+")
    p.add_argument("--model-dir",type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    model=IntentModel.from_directory(a.model_dir)
    print(json.dumps([model.predict(text) for text in a.text],indent=2))


if __name__=="__main__":main()
