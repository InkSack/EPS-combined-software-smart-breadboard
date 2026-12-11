"""V14: conservative second-pass aperture tracing using local measured geometry.

No synthetic grid pixel is deleted: weaker dark blobs must be small, similar in
size to visible holes, and independently bracketed by confirmed neighbours.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

def recover(a,g,bg,pts,areas,R,px,py,mask):
    if len(pts)<32:return np.empty((0,2)),[],np.zeros_like(mask)
    p=min(px,py); med=float(np.median(areas));diam=np.sqrt(med)
    # Scale adaptive contrast threshold and a small close, rather than a
    # global absolute white-board threshold. This also helps shadowed holes.
    k=max(3,min(19,round(p*.87)|1))
    close=cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    diff=close-g
    raw=(diff>max(12.,float(np.percentile(diff[mask],20))*.54 if mask.any() else 14.))
    n,lab,st,cent=cv2.connectedComponentsWithStats(raw.astype(np.uint8),8)
    ids=np.flatnonzero((st[:,4]>=max(4,.40*med))&(st[:,4]<=1.55*med)&
                      (st[:,2]>=max(2,diam*.46))&(st[:,3]>=max(2,diam*.46))&
                      (np.maximum(st[:,2],st[:,3])<=min(p*.78,diam*1.75))&
                      (np.maximum(st[:,2],st[:,3])<=1.65*np.minimum(st[:,2],st[:,3])))
    ids=ids[ids!=0]
    if not len(ids):return np.empty((0,2)),[],np.zeros_like(mask)
    tree=cKDTree(pts);cp=cent[ids];dd,_=tree.query(cp)
    ids=ids[dd>p*.31];cp=cent[ids]
    if not len(ids):return np.empty((0,2)),[],np.zeros_like(mask)
    # Seek four neighbours independently using local displacement; do not
    # extrapolate beyond boundaries or across the centre trench.
    offsets=np.array([[px,0],[-px,0],[0,py],[0,-py]])@R.T
    ds,nn=tree.query(cp[:,None,:]+offsets[None,:,:])
    present=ds<np.array([px,px,py,py])[None,:]*.27
    good=(present.sum(1)>=3)&((present[:,0]&present[:,1])|(present[:,2]&present[:,3]))
    # Additional centre check: midpoint of a pair must explain the actual
    # aperture centroid, not just an approximate grid-wide position.
    for i in np.flatnonzero(good):
        pairs=[(j,j+1) for j in (0,2) if present[i,j] and present[i,j+1]]
        if not any(np.linalg.norm((pts[nn[i,j]]+pts[nn[i,k]])*.5-cp[i])<.17*p for j,k in pairs):
            good[i]=False
    # Relative colour: an aperture is dark, not vividly coloured like a body.
    # Coloured boards themselves remain supported by their original trace.
    rgb=a.astype(np.int16); sat=rgb.max(2)-rgb.min(2)
    for i in np.flatnonzero(good):
        x,y,w,h,_=st[ids[i]];piece=lab[y:y+h,x:x+w]==ids[i]
        pix=rgb[y:y+h,x:x+w][piece];c=pix.mean(0)
        if c.max()-c.min()>62 or (mask[y:y+h,x:x+w]&piece).any():
            good[i]=False
    ids=ids[good];out=cp[good]
    links=[(tuple(cp[i]),tuple(pts[nn[i,j]])) for i in np.flatnonzero(good) for j in range(4) if present[i,j]]
    return out,links,np.isin(lab,ids)
