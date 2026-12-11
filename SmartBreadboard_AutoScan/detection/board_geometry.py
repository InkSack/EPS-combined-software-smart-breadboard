"""Infer probable breadboard support from the density of small dark hole-like features."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from PIL import Image

def grid_support(im):
    scale=min(1,900/max(im.size));w,h=[max(1,round(v*scale)) for v in im.size]
    a=np.asarray(im.resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)
    g=a.mean(2);sat=a.max(2)-a.min(2)
    bg=ndi.grey_closing(g,size=(13,13))
    m=(bg-g>45)&(g<145)&(sat<65)&(bg>155)
    lab,n=ndi.label(m);counts=np.bincount(lab.ravel());mark=np.zeros(g.shape,np.float32)
    for i,s in enumerate(ndi.find_objects(lab),1):
        if s is None:continue
        hh=s[0].stop-s[0].start;ww=s[1].stop-s[1].start
        if 2<=min(ww,hh) and max(ww,hh)<=14 and max(ww,hh)/min(ww,hh)<2.2 and 3<=counts[i]<=115:
            mark[(s[0].start+s[0].stop)//2,(s[1].start+s[1].stop)//2]=1
    # Try two density scales for boards with both small and large projected holes.
    if mark.sum()<85:return None
    mask=(ndi.uniform_filter(mark,size=45)*45**2>7.5)|(ndi.uniform_filter(mark,size=75)*75**2>16)
    mask=ndi.binary_closing(mask,iterations=5);mask=ndi.binary_fill_holes(mask)
    lab,n=ndi.label(mask);cnt=np.bincount(lab.ravel())
    keep=np.flatnonzero(cnt>=.025*w*h);keep=keep[keep!=0]
    if not len(keep):return None
    mask=np.isin(lab,keep)
    if mask.mean()<.07:return None
    # Soft expanded region to protect bodies near board edges/under wires.
    mask=ndi.binary_dilation(mask,iterations=12)
    # Estimate dominant grid skew from distances and angles between neighboring holes.
    points=np.column_stack(np.nonzero(mark))[...,::-1]
    dist,idx=cKDTree(points).query(points,k=5)
    dxy=points[idx[:,1:]]-points[:,None]
    ang=np.degrees(np.arctan2(dxy[...,1],dxy[...,0]))%90
    valid=(dist[:,1:]>=3)&(dist[:,1:]<=26)
    hist,_=np.histogram(ang[valid],bins=90,range=(0,90))
    sm=ndi.gaussian_filter1d(hist.astype(float),1.8,mode='wrap')
    peak=int(sm.argmax());strength=sm[peak]/max(1e-8,sm.mean())
    angle=float(peak+.5 if peak<45 else peak-89.5)
    if strength<2.5 or abs(angle)<7:angle=0.
    return mask,scale,angle

def supported(box,support):
    if support is None:return True
    mask,scale,*_=support
    x,y,r,b=[round(v*scale) for v in box]
    x=max(0,x);y=max(0,y);r=min(mask.shape[1],r);b=min(mask.shape[0],b)
    if r<=x or b<=y:return False
    return mask[y:b,x:r].mean()>=.22
