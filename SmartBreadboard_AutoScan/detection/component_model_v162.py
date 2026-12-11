"""Local supervised appearance model; no network or neural runtime.
Two trained ExtraTrees heads: object-vs-background and package family.
Tree arrays exported as plain NPZ, never a Python pickle.
"""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from visual_cues import features
from detector import Prediction
BACKGROUND='Background / board structure'

def descriptor(im):
    im=im.convert('RGB')
    # Long-axis normalization supports arbitrary axial orientations; pool
    # original and reversed directions to avoid labelling polarity mistakes.
    if im.height>im.width:im=im.transpose(Image.Transpose.ROTATE_90)
    x=np.asarray(im.resize((72,48),Image.Resampling.BILINEAR),np.float32)/255
    hsv=cv2.cvtColor(x,cv2.COLOR_RGB2HSV);g=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    # Explicit material proportions and central-vs-border contrast.
    y,z=np.mgrid[:48,:72];mid=((z-35.5)/29)**2+((y-23.5)/18)**2<=1
    col=x/(x.sum(2,keepdims=True)+.02)
    f=[]
    for a in (g,hsv[:,:,1],*col.transpose(2,0,1),x[:,:,0]-x[:,:,1],x[:,:,1]-x[:,:,2]):
        for m in (mid,~mid):
            q=a[m];f.extend([q.mean(),q.std(),*np.quantile(q,[.1,.25,.5,.75,.9])])
    # Metal cap highlight, dark body, coloured dome, striped axial body.
    bright=(g>.54)&(hsv[:,:,1]<.29)
    dark=g<.24
    for q in (bright,dark,(hsv[:,:,1]>.60),(x[:,:,1]>1.08*x[:,:,0]),(x[:,:,2]<.34*x[:,:,1])):
        f.extend([q[mid].mean(),q[~mid].mean()])
    # Fourier periodicity: repeated apertures and marking crop texture.
    patch=g-cv2.GaussianBlur(g,(0,0),2.2);den=np.mean(patch**2)+1e-6
    for d in (3,5,7,9,12,16,20):
        f.extend([np.mean(patch[:,d:]*patch[:,:-d])/den,np.mean(patch[d:]*patch[:-d])/den])
    return np.r_[features(im),np.asarray(f,np.float32)].astype(np.float32)

def encode_forest(forest,prefix,out):
    starts=[];left=[];right=[];feature=[];thr=[];vals=[]
    for est in forest.estimators_:
        t=est.tree_;n=len(left);starts.append(n)
        left.extend(np.where(t.children_left>=0,t.children_left+n,-1))
        right.extend(np.where(t.children_right>=0,t.children_right+n,-1));feature.extend(t.feature);thr.extend(t.threshold)
        v=t.value[:,0,:].astype(np.float32);v/=np.maximum(v.sum(1,keepdims=True),1e-9);vals.extend(v)
    for k,v in [('starts',np.asarray(starts,np.int32)),('left',np.asarray(left,np.int32)),('right',np.asarray(right,np.int32)),('feature',np.asarray(feature,np.int16)),('threshold',np.asarray(thr,np.float32)),('values',np.asarray(vals,np.float32)),('classes',forest.classes_.astype(str))]:
        out[prefix+k]=v

def predict_forest(x,f,prefix):
    starts=f[prefix+'starts'];left=f[prefix+'left'];right=f[prefix+'right'];feat=f[prefix+'feature'];th=f[prefix+'threshold'];values=f[prefix+'values']
    n=len(x);nodes=np.broadcast_to(starts,(n,len(starts))).copy()
    rows=np.arange(n)[:,None]
    for _ in range(40):
        active=left[nodes]>=0
        if not active.any():break
        k=np.maximum(0,feat[nodes]);a=x[rows,k]
        nodes=np.where(active,np.where(a<=th[nodes],left[nodes],right[nodes]),nodes)
    return values[nodes].mean(1)

class ComponentModel:
    def __init__(self,path=None):
        path=Path(path or Path(__file__).resolve().parent/'models/component_context_v162.npz')
        with np.load(path,allow_pickle=False) as f:self.data={k:f[k] for k in f.files}
        self.classes=self.data['label_classes'].tolist()
    def probabilities(self,crops):
        if not crops:return np.empty(0),np.empty((0,len(self.classes)))
        X=np.stack([descriptor(im if isinstance(im,Image.Image) else Image.fromarray(im)) for im in crops])
        body=predict_forest(X,self.data,'body_')[:,list(self.data['body_classes']).index('body')]
        label=predict_forest(X,self.data,'label_')
        return body,label
    def classify(self,crops,floor=.55):
        b,p=self.probabilities(crops);out=[]
        for obj,a in zip(b,p):
            k=np.argsort(a)[::-1];name=self.classes[k[0]];s=float(a[k[0]]);margin=s-float(a[k[1]])
            out.append((float(obj),Prediction(name if obj>=.67 and s>=floor and margin>=.12 else None,name,'V16.2 trained appearance',None,margin,0,s)))
        return out
