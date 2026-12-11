"""Per-aperture self-reference from adjacent holes and optional earlier image.
Not an occupancy proof: empty breadboard spring contacts also reflect light."""
import numpy as np
import cv2
from lead_trace import remap

class HoleEvidence:
    def __init__(self,tracer):
        self.s=tracer.s;self.tracer=tracer
        r=max(4,round(self.s*.42));a=np.arange(-r,r+1)
        xx,yy=np.meshgrid(a,a);self.delta=np.stack([xx,yy],-1)
        self.core=(xx*xx+yy*yy)<(r*.72)**2
        self.ring=(xx*xx+yy*yy)>(r*.84)**2
        self.q=tracer.xy
        # Compare local template patches and ignore known component-covered sites.
        self.patches=np.stack([remap(tracer.gray,q+self.delta) for q in self.q])
        self.clean=np.array([not s.rail and remap(tracer.mask_count,q[None,:])[0]<=.1 for s,q in zip(tracer.m.sites,self.q)])
        self.cache={}
    def norm(self,p):
        return p-np.median(p[self.ring])
    def evidence(self,i):
        if i in self.cache:return self.cache[i]
        q=self.q[i];dist=np.linalg.norm(self.q-q,axis=1);inds=np.argsort(dist)
        choices=[j for j in inds if j!=i and self.clean[j]][:24]
        if len(choices)<8:
            return {'empty_similarity':None,'hole_novelty':0.}
        template=np.median([self.norm(self.patches[j]) for j in choices],axis=0)
        t=template[self.core];scale=max(20.,float(np.percentile(t,90)-np.percentile(t,10)),float(np.std(t)*2))
        # Local subpixel drift compensated, so geometric grid errors are not
        # counted as object occupancy.
        scores=[]
        for dx in (-2,0,2):
            for dy in (-2,0,2):
                p=self.norm(remap(self.tracer.gray,q+self.delta+[dx,dy]))[self.core]
                rmse=float(np.sqrt(np.mean(np.minimum(np.abs(p-t),100)**2))/scale)
                if np.std(p)>3 and np.std(t)>3:
                    corr=float(np.corrcoef(p,t)[0,1])
                else:corr=0.
                scores.append((.70*rmse+.30*(1-corr),corr))
        loss,corr=min(scores)
        out={'empty_similarity':float(np.clip(1-loss,0,1)),'hole_novelty':float(np.clip(loss,0,1)),'template_corr':corr}
        self.cache[i]=out;return out
