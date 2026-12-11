"""Opt-in, local correction memory; only embeddings and user-supplied labels."""
import os
from pathlib import Path
import numpy as np
IGNORE='Ignore / background'
DEFAULT=Path(os.getenv('LOCALAPPDATA',str(Path.home()/'.local/share')))/'EPS_Smart_Breadboard'/'visual_memory_v10.npz'
class Memory:
    def __init__(self,path=DEFAULT):
        self.path=Path(path);self.labels=[];self.vectors=np.empty((0,768),np.float32)
        if self.path.exists():
            with np.load(self.path,allow_pickle=False) as d:
                labels=d['labels'].tolist();v=d['vectors'].astype(np.float32)
            if v.shape!=(len(labels),768) or not np.isfinite(v).all() or len(labels)>4000:raise ValueError('Invalid correction memory')
            self.labels=labels;self.vectors=v
    def add(self,label,vecs):
        label=label.strip()
        if not label or len(label)>80:raise ValueError('Enter a component label (1–80 characters).')
        v=np.asarray(vecs,np.float32)
        if v.ndim!=2 or v.shape[1]!=768 or not np.isfinite(v).all():raise ValueError('Invalid visual features')
        labels=(self.labels+[label]*len(v))[-4000:];vectors=np.concatenate([self.vectors,v])[-4000:]
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp.npz')
        np.savez_compressed(temp,labels=np.array(labels),vectors=vectors)
        os.replace(temp,self.path);self.labels=labels;self.vectors=vectors
    def match(self,vecs):
        if not self.labels:return None
        # A single accidental matching view must not silently override
        # the pretrained model. Compare each view against each saved label.
        v=np.asarray(vecs)
        if v.ndim!=2 or not len(v):return None
        sim=v@self.vectors.T*.5
        names=sorted(set(self.labels));lab=np.array(self.labels)
        a=np.column_stack([sim[:,lab==n].max(1) for n in names])
        avg=a.mean(0);i=int(avg.argmax());score=float(avg[i])
        competing=np.delete(avg,i);delta=score-float(competing.max()) if len(competing) else score
        if score>=.91 and delta>=.055 and np.count_nonzero((a.argmax(1)==i)&(a[:,i]>=.88))>=max(1,(2*len(v)+2)//3):
            return names[i],score
        return None
    def clear(self):
        self.path.unlink(missing_ok=True);self.labels=[];self.vectors=np.empty((0,768),np.float32)
