"""Rank burst frames using several original-resolution board regions."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
def metric(im,roi=None):
    im=im.crop(roi) if roi else im
    a=np.asarray(im.convert('L'),dtype=np.float32);h,w=a.shape
    sharp=[]
    for ry in (.22,.5,.78):
        for rx in (.22,.5,.78):
            y,x=round(h*ry),round(w*rx);r=max(16,min(180,h//7,w//7))
            p=a[max(0,y-r):min(h,y+r),max(0,x-r):min(w,x+r)]
            # A light prefilter suppresses high-gain pixel noise, not actual body edges.
            p=ndi.gaussian_filter(p,.65)
            sharp.append(float((np.mean(np.diff(p,axis=0)**2)+np.mean(np.diff(p,axis=1)**2))/2))
    edge=float(np.median(sharp));clip=float(np.mean((a<=8)|(a>=250)))
    light=float(a.mean())
    rank=(.75*edge+.25*np.mean(sharp))*(1-clip)*max(.2,1-abs(light-135)/180)
    return {'sharpness':edge,'clip':clip,'light':light,'rank':float(rank),'regions':sharp}
def best_frame(frames,roi=None):
    scored=[(metric(im,roi),im) for im in frames]
    q,im=max(scored,key=lambda r:r[0]['rank']);return im,q
def motion(im,previous):
    a=np.asarray(im.convert('L').resize((80,60)),dtype=np.float32)
    return a, float(np.mean(np.abs(a-previous))) if previous is not None else 255.
