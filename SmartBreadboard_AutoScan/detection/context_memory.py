"""Opt-in local appearance-tag memory for registered-board scans."""
from pathlib import Path
import os
import numpy as np
from PIL import Image
from component_model_v162 import descriptor
P=Path(os.getenv('LOCALAPPDATA',str(Path.home()/'.local/share')))/'EPS_Smart_Breadboard'/'memory_v162.npz'
class ContextMemory:
    def __init__(self,path=P):
        self.path=Path(path);self.labels=[];self.vectors=[]
        if self.path.exists():
            with np.load(self.path,allow_pickle=False) as d:
                self.labels=d['labels'].tolist();self.vectors=list(d['vectors'])
    def vectors_for(self,im):
        return np.stack([descriptor(im),descriptor(im.transpose(Image.Transpose.ROTATE_180)),descriptor(im.transpose(Image.Transpose.ROTATE_90))])
    def add(self,label,im):
        if not label.strip() or len(label)>80:raise ValueError('Enter a label.')
        v=self.vectors_for(im)
        self.labels=(self.labels+[label]*len(v))[-1500:];self.vectors=(self.vectors+list(v))[-1500:]
        self.path.parent.mkdir(parents=True,exist_ok=True);tmp=self.path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,labels=np.array(self.labels),vectors=np.stack(self.vectors));os.replace(tmp,self.path)
    def match(self,im):
        if not self.labels:return None
        q=self.vectors_for(im);v=np.stack(self.vectors)
        # Relative L2 on HOG/material descriptors; require two close views
        # and separation from competing tags. No automatic self-training.
        if q.shape[1]!=v.shape[1]:return None
        scale=np.maximum(np.sqrt((q*q).mean(1))[:,None],.01)
        d=np.sqrt(((q[:,None,:]-v[None,:,:])**2).mean(2))/scale
        labels=sorted(set(self.labels));ll=np.array(self.labels)
        ranks=sorted((float(np.median(d[:,ll==c].min(1))),c) for c in labels)
        best,c=ranks[0];margin=ranks[1][0]-best if len(ranks)>1 else 1
        return (c,float(max(0,1-best))) if best<.095 and margin>.035 else None
    def clear(self):
        self.path.unlink(missing_ok=True);self.labels=[];self.vectors=[]
