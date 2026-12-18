"""Deterministic, train-only vocabulary for a bounded CLINC150 intent pilot."""
from collections import Counter
import re
import numpy as np

SPECIAL = ("<pad>", "<unk>", "<route>")


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def prepare(raw, classes=20, max_words=512, context=16):
    if classes < 2 or context < 2 or max_words < 1:
        raise ValueError("Invalid dataset configuration")
    labels = sorted({label for _,label in raw["train"] if label != "oos"})[:classes]
    if len(labels) != classes:
        raise ValueError("Not enough intents")
    selected = set(labels)
    rows = {split:[(s,l) for s,l in raw[split] if l in selected]
            for split in ("train","val","test")}
    # Remove token-identical cross-split inputs, independently of their labels.
    # Keep the official train split intact; do not move rows between splits.
    seen = set()
    removed = {}
    for split in rows:
        old = rows[split]
        rows[split] = [(s,l) for s,l in old if tuple(words(s)) not in seen]
        removed[split] = len(old)-len(rows[split])
        seen.update(tuple(words(s)) for s,l in old)
        if set(l for _,l in rows[split]) != selected:
            raise ValueError(f"Missing selected class in {split}")
    counts = Counter(t for s,_ in rows["train"] for t in words(s)[:context-1])
    vocab = list(SPECIAL) + [f"<intent:{l}>" for l in labels]
    vocab += sorted(counts, key=lambda t:(-counts[t],t))[:max_words]
    lookup = {t:i for i,t in enumerate(vocab)}
    label_ids = {l:lookup[f"<intent:{l}>"] for l in labels}
    data = {}
    stats = {}
    for split,records in rows.items():
        x = np.zeros((len(records),context), np.int32)
        y = np.empty(len(records),np.int32)
        unknown = total = truncated = 0
        for i,(s,l) in enumerate(records):
            tokens = words(s)
            truncated += len(tokens)>context-1
            ids = [lookup.get(t,1) for t in tokens[:context-1]]
            unknown += ids.count(1)
            total += len(ids)
            x[i,:len(ids)] = ids
            x[i,-1] = 2
            y[i] = label_ids[l]
        stats[split] = {"examples":len(y),"cross_split_removed":removed[split],
                        "unknown_fraction":unknown/max(1,total),"truncated":truncated}
        data[split] = (x,y)
    return data,vocab,labels,stats


def classification_metrics(pred,y,label_ids):
    f1=[]
    for label in label_ids:
        tp = np.sum((pred==label)&(y==label))
        denom = np.sum(pred==label)+np.sum(y==label)
        f1.append(float(2*tp/max(1,denom)))
    return {"accuracy":float(np.mean(pred==y)), "macro_f1":float(np.mean(f1)),
            "examples":len(y)}


def fit_naive_bayes(x,y,label_ids,vocab_size):
    # Laplace-smoothed multinomial baseline, sharing train-only tokenization.
    counts=np.ones((len(label_ids),vocab_size),np.float64)
    prior=np.array([np.sum(y==l) for l in label_ids],np.float64)
    for i,label in enumerate(label_ids):
        ids=x[y==label].ravel()
        np.add.at(counts[i],ids[(ids!=0)&(ids!=2)],1)
    log_prob=np.log(counts/counts.sum(1,keepdims=True))
    log_prob[:,[0,2]]=0
    return log_prob,np.log(prior/prior.sum())


def predict_naive_bayes(x,model,label_ids):
    log_prob,log_prior=model
    scores=log_prob[:,x].sum(-1).T+log_prior
    return np.asarray(label_ids)[scores.argmax(1)]
