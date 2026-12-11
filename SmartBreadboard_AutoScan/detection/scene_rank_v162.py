"""Board-context ranking. Trained on actual proposal failures, not isolated crops."""
from pathlib import Path
from dataclasses import replace
import numpy as np
import cv2
from PIL import Image
from detector import Detection,Prediction
from component_model_v162 import ComponentModel,predict_forest,descriptor
from board_scene_v162 import body_candidates,Candidate,P
from board_registration import project
from scene import overlap
ROOT=Path(__file__).resolve().parent

def proposals(im,reg):
    cs,a,T=body_candidates(im,reg)
    # A reflective cap or dome can be split from the body by a highlight.
    # Add nearby compact-part unions, then let the learned ranker select
    # complete bodies. Do not automatically merge adjacent components.
    for i,c in enumerate(cs.copy()):
        x,y,X,Y=c.plane_box;area=(X-x)*(Y-y)
        if area<.9*P*P:continue
        for d in cs[:i]:
            q,w,Q,W=d.plane_box
            if min(X,Q)-max(x,q)<-.15*P or min(Y,W)-max(y,w)<-.22*P:continue
            l,t,r,b=min(x,q),min(y,w),max(X,Q),max(Y,W)
            ar=(r-l)*(b-t)
            if ar>1.8*max(area,(Q-q)*(W-w)) or ar<1.08*max(area,(Q-q)*(W-w)):continue
            if max(r-l,b-t)>9*P:continue
            mask=np.zeros((b-t,r-l),np.uint8)
            mask[y-t:Y-t,x-l:X-l]|=c.mask;mask[w-t:W-t,q-l:Q-l]|=d.mask
            pts=project(np.linalg.inv(T),[[l,t],[r,t],[r,b],[l,b]])
            bb=(max(0,int(pts[:,0].min())),max(0,int(pts[:,1].min())),min(im.width,int(np.ceil(pts[:,0].max()))),min(im.height,int(np.ceil(pts[:,1].max()))))
            sig=dict(c.signals);sig.update(area_pitch2=float(mask.sum()/P**2),width_pitch=(r-l)/P,height_pitch=(b-t)/P,fill=float(mask.mean()),observed_fraction=(c.signals['observed_fraction']+d.signals['observed_fraction'])/2,chroma=max(c.signals['chroma'],d.signals['chroma']),name='merged')
            if not any(overlap(bb,e.box)[0]>.88 for e in cs):cs.append(Candidate(bb,(l,t,r,b),mask,a[t:b,l:r].copy(),max(c.evidence,d.evidence),sig))
    return cs

def extract(im,cs,model):
    if not cs:return np.zeros((0,1),np.float32),np.zeros((0,len(model.classes))),np.zeros(0)
    desc=np.stack([descriptor(Image.fromarray(c.crop)) for c in cs])
    orig=np.stack([descriptor(im.crop(c.box)) for c in cs])
    BP=lambda d:predict_forest(d,model.data,'body_')[:,list(model.data['body_classes']).index('body')]
    b=(BP(desc)+BP(orig))*.5
    a=(predict_forest(desc,model.data,'label_')+predict_forest(orig,model.data,'label_'))*.5
    s=[]
    for c in cs:
        z=c.signals;m=c.mask.astype(bool);crop=c.crop.astype(np.float32);h,w=m.shape
        yy,xx=np.where(m);y,x=np.mgrid[:h,:w];g=cv2.cvtColor(c.crop,cv2.COLOR_RGB2GRAY).astype(float)
        hsv=cv2.cvtColor(c.crop,cv2.COLOR_RGB2HSV);hp=hsv[:,:,0];sat=hsv[:,:,1];v=hsv[:,:,2]
        # Local support around the body: shadow fragments tend to have
        # substrate hue, very low colour consistency and uneven silhouette.
        s.append([z['observed_fraction'],z['area_pitch2'],min(z['width_pitch'],z['height_pitch']),max(z['width_pitch'],z['height_pitch']),z['fill'],z['chroma'],z['dark_delta'],float(z['name']=='merged'),c.evidence,
        (sat[m]>85).mean(),(sat[m]>150).mean(),(g[m]<80).mean(),(g[m]>180).mean(),
        ((sat[m]<85)&(v[m]>140)).mean(),*np.histogram(hp[m],bins=9,range=(0,180))[0]/m.sum()])
    # Retain whole descriptor for class correction, but use fewer context
    # variables for ranker to reduce background memorisation.
    ctx=np.c_[np.asarray(s,np.float32),b,a]
    return np.c_[ctx,desc,orig].astype(np.float32),a,b

class SceneRanker:
    def __init__(self,model=None):
        self.model=model or ComponentModel()
        with np.load(ROOT/'models/scene_rank_v162.npz',allow_pickle=False) as f:self.data={k:f[k] for k in f.files}
    def scores(self,im,cs):
        X,a,b=extract(im,cs,self.model)
        if not cs:return [],[],[]
        o=predict_forest(X[:,:44],self.data,'object_')[:,list(self.data['object_classes']).index('body')]
        lab=predict_forest(X,self.data,'scene_')
        return o,lab,a
    def scan(self,im,reg,floor=.55,roi=None):
        cs=proposals(im,reg);o,lab,a=self.scores(im,cs)
        out=[];accepted=[]
        for k in np.argsort(o)[::-1]:
            c=cs[k];box=c.box
            if roi and not (roi[0]<=sum(box[::2])/2<=roi[2] and roi[1]<=sum(box[1::2])/2<=roi[3]):continue
            if o[k]<.50 and not (o[k]>=.20 and a[k].max()>=.68 and c.signals['area_pitch2']>=.65):continue
            if any(overlap(box,q)[0]>.22 or overlap(box,q)[1]>.63 for q in accepted):continue
            names=self.data['scene_classes'];j=lab[k].argsort()[::-1]
            # Combine source-trained general appearance and context head;
            # preserve arbitrary families rather than coercing to seen scenes.
            scores={n:float(a[k,i]) for i,n in enumerate(self.model.classes)}
            for i,n in enumerate(names):scores[n]=scores.get(n,0)*.35+float(lab[k,i])*.75
            sorted_scores=sorted(scores.items(),key=lambda q:q[1],reverse=True)
            name,s=sorted_scores[0];margin=s-sorted_scores[1][1]
            # Closed-set scores are similarity/votes, not calibrated probabilities.
            label=name if name!='Unspecified dipped component' and s>=floor and margin>=.11 else None
            pred=Prediction(label,name,'Context match' if label else 'Review visual type',None,margin,0,min(1.,s))
            accepted.append(box);out.append(Detection(box,pred))
        out.sort(key=lambda q:(q.box[1],q.box[0]))
        return out,{'proposals':len(cs),'structural_rejected':len(cs)-len(out)}
