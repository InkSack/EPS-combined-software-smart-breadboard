"""Observed breadboard geometry, independent of neural component predictions.

Never equate an expected pin location with a visible empty hole. Only actual,
small dark apertures supported by a repeated lattice enter the suppression mask.
Rail traces are observed narrow red/blue stripes; trench is a visual suggestion.
All coordinates are in the supplied image, not an electrical netlist.
"""
from dataclasses import dataclass
import math
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import cv2

@dataclass
class BoardMap:
    size:tuple
    holes:np.ndarray
    links:list
    rails:list
    gaps:list
    mask:np.ndarray
    foreground:np.ndarray
    pitch:float=0.
    angle:float=0.
    confidence:float=0.
    reference:str='No reference'
    recovered:int=0
    # Mask is in analysis-scale coordinates, never used to alter classifier input.
    def __post_init__(self):
        self.scale=self.mask.shape[1]/self.size[0]
        self.yscale=self.mask.shape[0]/self.size[1]
        self._fg=cv2.integral(self.foreground.astype(np.uint8),sdepth=cv2.CV_32S)
        self._known=cv2.integral((self.mask & self.foreground).astype(np.uint8),sdepth=cv2.CV_32S)
    @property
    def valid(self):return self.confidence>=.5 and len(self.holes)>=24
    def summary(self):
        return {'holes':len(self.holes),'links':len(self.links),'rails':len(self.rails),'gap_traces':len(self.gaps),'pitch':round(self.pitch,2),'angle':round(self.angle,1),'quality':round(float(self.confidence),3),'reference':self.reference,'valid':bool(self.valid),'recovered_apertures':int(self.recovered)}
    def export(self):
        return {'image_size':list(self.size),'summary':self.summary(),'observed_holes':self.holes.tolist(),'grid_links':self.links,'rail_traces':self.rails,'possible_centre_gaps':self.gaps,'note':'Visual geometry only; no electrical connectivity or occupied-hole inference.'}
    def mask_for(self,box):
        x,y,r,b=box
        # Full-frame resize then crop avoids coordinates drifting under ROI.
        src=Image.fromarray(self.mask.astype(np.uint8)*255).resize(self.size,Image.Resampling.NEAREST)
        return np.asarray(src.crop((x,y,r,b)))>0
    def board_only(self,box):
        """High precision rejection of observed structural pixels, not predictions."""
        if not self.valid:return False
        x,y,r,b=box
        x=max(0,min(self.mask.shape[1],round(x*self.scale)));r=max(0,min(self.mask.shape[1],round(r*self.scale)))
        y=max(0,min(self.mask.shape[0],round(y*self.yscale)));b=max(0,min(self.mask.shape[0],round(b*self.yscale)))
        if r<=x or b<=y:return False
        def sm(a):return int(a[b,r])-int(a[y,r])-int(a[b,x])+int(a[y,x])
        f=sm(self._fg);k=sm(self._known);p=self.pitch*self.scale
        # Do not reject low-contrast bodies merely because no foreground was found.
        # Require substantial observed board evidence and very little residual.
        return f>=max(3,.025*p*p) and k/f>=.86 and f-k<=max(3,.08*p*p) and k/(max(1,(r-x)*(b-y)))>=.05
    def overlay(self,im):
        """Export observable geometry as a view, leaving input unchanged."""
        out=im.copy().convert('RGB');d=ImageDraw.Draw(out)
        for a,b in self.links:d.line((*a,*b),fill='#2fa9a8',width=max(1,round(self.pitch*.065)))
        for a,b,c in self.rails:d.line((*a,*b),fill='#f45858' if c=='red' else '#39a6ff',width=max(2,round(self.pitch*.15)))
        for a,b in self.gaps:d.line((*a,*b),fill='#f3ce6b',width=max(1,round(self.pitch*.10)))
        rr=max(1,self.pitch*.14)
        for x,y in self.holes:d.ellipse((x-rr,y-rr,x+rr,y+rr),outline='#25efdc',width=max(1,round(self.pitch*.08)))
        return out

def _empty(size,shape,fg,reference='No reference'):
    return BoardMap(size,np.empty((0,2)),[],[],[],np.zeros(shape,bool),fg,reference=reference)

def _candidates(a,min_size=2,colored=False):
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.float32)
    sat=a.max(2).astype(float)-a.min(2)
    # 23-pixel closing handles both tiny and medium apertures at analysis scale.
    bg=cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((45,45) if colored else (23,23),np.uint8))
    diff=bg-g
    f=(diff>26)&((g<205)|(sat>25))
    # A dark hole against a light or coloured breadboard. No fixed white-board requirement.
    if colored:
        # Local contrast for unusually dark/large hole patterns, where broad
        # morphological closing merges apertures into their surroundings.
        sm=cv2.GaussianBlur(g,(0,0),1.8)
        local=cv2.GaussianBlur(sm,(0,0),max(5,min(15,max(a.shape[:2])*.012)))-sm
        raw=(local>5)&(g<155)
        min_size=max(min_size,round(max(a.shape[:2])*.010))
    else:raw=(diff>33)&(g<177)&(sat<64)&(bg>g+34)
    n,lab,stats,cen=cv2.connectedComponentsWithStats(raw.astype(np.uint8),8)
    mx=max(12,min(53 if colored else 26,round(max(a.shape[:2])*(.052 if colored else .027))))
    ids=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if min_size<=min(w,h) and max(w,h)<=mx and max(w,h)/min(w,h)<1.9 and .33*w*h<=area<=w*h and area>=4:
            ids.append(i)
    return g,sat,bg,f,lab,stats,np.array(ids,dtype=int),cen

def _peak_pitch(d,diam):
    d=np.asarray(d)
    d=d[(d>=max(3,diam*1.45))&(d<=min(95,diam*5.8+5))]
    if len(d)<10:return 0.
    # Nearest directional neighbors, rather than long harmonics.
    bins=np.arange(0,102,1.)
    hist,_=np.histogram(d,bins);sm=ndi.gaussian_filter1d(hist.astype(float),1)
    p=np.argmax(sm)+.5
    near=d[np.abs(d-p)<=max(1.8,p*.20)]
    return float(np.median(near)) if len(near)>=8 else 0.

def _rail_lines(a,points,R,pitch,span):
    # Trace only long, narrow straight colour markings near the outside of a
    # confirmed grid. Wires cannot be erased merely for being red/blue.
    if len(points)<40:return [],np.zeros(a.shape[:2],bool)
    uv=points@R;lo=np.percentile(uv,1,axis=0);hi=np.percentile(uv,99,axis=0)
    axis=int(np.argmax(hi-lo));orth=1-axis
    masks=[]; candidates=[]
    aa=a.astype(np.int16)
    for color,ch in [('red',0),('blue',2)]:
        other=[i for i in range(3) if i!=ch]
        raw=(aa[:,:,ch]-np.maximum(aa[:,:,other[0]],aa[:,:,other[1]])>17)&(aa[:,:,ch]>75)
        masks.append(raw)
        strokes=cv2.HoughLinesP((raw*255).astype('uint8'),1,np.pi/180,max(20,round(pitch*3)),minLineLength=max(18,round(max(7*pitch,.34*(hi[axis]-lo[axis])))),maxLineGap=max(2,round(pitch*.9)))
        if strokes is None:continue
        for seg in strokes.reshape(-1,4):
            p,q=np.array(seg[:2],float),np.array(seg[2:],float);pq=np.vstack((p,q))@R
            v=pq[1]-pq[0]
            if abs(v[orth])>max(2,.10*abs(v[axis])):continue
            if abs(v[axis])<max(6*pitch,.31*(hi[axis]-lo[axis])):continue
            loc=pq[:,orth].mean();side=0 if loc<(lo[orth]+hi[orth])/2 else 1
            if abs(loc-(lo[orth] if side==0 else hi[orth]))>5.0*pitch:continue
            # Thin stripe, supported by real same-colour pixels along its length.
            ln=np.zeros(raw.shape,np.uint8);cv2.line(ln,tuple(p.astype(int)),tuple(q.astype(int)),1,max(1,round(pitch*.12)))
            wider=np.zeros(raw.shape,np.uint8);cv2.line(wider,tuple(p.astype(int)),tuple(q.astype(int)),1,max(3,round(pitch*.70)))
            n=int(np.count_nonzero(raw & (ln>0))); nw=int(np.count_nonzero(raw & (wider>0)))
            if n<.48*np.count_nonzero(ln) or nw>max(1,n)*4.0:continue
            candidates.append((p,q,color,side,loc,raw,abs(v[axis])))
    # Require a nearby parallel opposite-colour stripe on the same side.
    rails=[];mask=np.zeros(a.shape[:2],bool)
    for p,q,col,side,loc,raw,length in sorted(candidates,key=lambda v:v[-1],reverse=True):
        if not any(c!=col and sd==side and .28*pitch<abs(loc-l)<3.4*pitch for _,_,c,sd,l,*_ in candidates):continue
        if any(c==col and abs(((np.array([a,b])@R)[:,orth].mean())-loc)<.35*pitch for a,b,c in rails):continue
        ln=np.zeros(raw.shape,np.uint8);cv2.line(ln,tuple(p.astype(int)),tuple(q.astype(int)),1,max(1,round(pitch*.12)))
        rails.append((tuple(p),tuple(q),col));mask|=raw&(ln>0)
    return rails,mask

def _gap_traces(points,R,px,py):
    uv=points@R;span=np.ptp(uv,axis=0);axis=int(np.argmax(span));orth=1-axis
    p=[px,py][orth];p_along=[px,py][axis]
    # Cluster observed row coordinates. Perspective can invalidate this global
    # hypothesis, in which case the trench remains unspecified.
    order=np.argsort(uv[:,orth]);clusters=[]
    for i in order:
        t=uv[i,orth]
        if not clusters or t-np.mean([uv[j,orth] for j in clusters[-1]])>.22*p:clusters.append([i])
        else:clusters[-1].append(i)
    rows=[]
    for c in clusters:
        r=uv[c]
        if len(c)>=5 and np.ptp(r[:,axis])>=4*p_along:rows.append((r[:,orth].mean(),np.percentile(r[:,axis],10),np.percentile(r[:,axis],90)))
    out=[]
    for i in range(2,len(rows)-3):
        delta=rows[i+1][0]-rows[i][0]
        if not 1.55*p<=delta<=3.6*p:continue
        near=[rows[j+1][0]-rows[j][0] for j in (i-2,i-1,i+1,i+2)]
        if not all(.72*p<=v<=1.35*p for v in near):continue
        l=max(rows[i][1],rows[i+1][1]);r=min(rows[i][2],rows[i+1][2])
        if r-l<4*p_along:continue
        a=np.zeros((2,2));a[:,axis]=[l,r];a[:,orth]=(rows[i][0]+rows[i+1][0])/2
        a=a@R.T;out.append((tuple(a[0]),tuple(a[1])))
    return out

def _build(im,reference=None,min_size=2,colored=False):
    im=im.convert('RGB');W,H=im.size;scale=min(1,1400/max(W,H))
    a=np.asarray(im.resize((max(1,round(W*scale)),max(1,round(H*scale))),Image.Resampling.BILINEAR))
    g,sat,bg,fg,lab,stats,ids,cen=_candidates(a,min_size,colored)
    if len(ids)<24:return _empty(im.size,g.shape,fg)
    # Limit very noisy images; largest candidate sets can indicate texture rather than a board.
    if len(ids)>8500:return _empty(im.size,g.shape,fg)
    pts=cen[ids];tree=cKDTree(pts)
    dd,ii=tree.query(pts,k=min(11,len(pts)))
    vec=pts[ii[:,1:]]-pts[:,None];dist=dd[:,1:]
    diam=float(np.median(np.sqrt(stats[ids,4])))
    good=(dist>=max(3,1.35*diam))&(dist<=min(95,diam*5.9+5))
    angle=np.degrees(np.arctan2(vec[:,:,1],vec[:,:,0]))%90
    hist,_=np.histogram(angle[good],bins=90,range=(0,90),weights=1/np.maximum(dist[good],1))
    sm=ndi.gaussian_filter1d(hist,1.8,mode='wrap');k=int(sm.argmax());strength=sm[k]/max(1e-9,sm.mean())
    if strength<2.45:return _empty(im.size,g.shape,fg)
    th=math.radians(k+.5 if k<45 else k-89.5);R=np.array([[math.cos(th),-math.sin(th)],[math.sin(th),math.cos(th)]])
    vv=vec@R;ax=np.abs(vv)
    nearx=good&(ax[:,:,1]<.24*ax[:,:,0]);neary=good&(ax[:,:,0]<.24*ax[:,:,1])
    # Minimum valid distance for each point and direction, suppress harmonics.
    xx=np.min(np.where(nearx,ax[:,:,0],np.inf),axis=1);yy=np.min(np.where(neary,ax[:,:,1],np.inf),axis=1)
    px=_peak_pitch(xx[np.isfinite(xx)],diam);py=_peak_pitch(yy[np.isfinite(yy)],diam)
    if not px or not py or max(px,py)/min(px,py)>1.85:return _empty(im.size,g.shape,fg)
    p=(px+py)/2
    aX=nearx&(ax[:,:,0]>.66*px)&(ax[:,:,0]<1.40*px)
    aY=neary&(ax[:,:,1]>.66*py)&(ax[:,:,1]<1.40*py)
    # Strong nodes with evidence on both axes; extend along well-supported rows.
    core=aX.any(1)&aY.any(1)
    if core.sum()<18:return _empty(im.size,g.shape,fg)
    include=core.copy()
    for _ in range(2):
        adj=(aX|aY)&include[ii[:,1:]]
        include |= (adj.sum(1)>=2)|((adj.sum(1)>=1)&((aX.sum(1)>=2)|(aY.sum(1)>=2)))
    # Connected components in the two-axis graph. Isolated lookalike patterns do not count.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows,cols=np.nonzero((aX|aY)&include[:,None]&include[ii[:,1:]])
    dest=ii[rows,cols+1];graph=coo_matrix((np.ones(len(rows)),(rows,dest)),shape=(len(pts),len(pts)))
    _,labels=connected_components(graph,directed=False)
    keep=np.bincount(labels[core]);valid_labels=np.flatnonzero(keep>=12)
    include &= np.isin(labels,valid_labels)
    if include.sum()<24:return _empty(im.size,g.shape,fg)
    # Confidence describes sufficient coherent lattice evidence, not calibrated probability.
    qual=min(.98,.50+.16*min(1,core.sum()/100)+.18*min(1,strength/8)+.10*min(1,include.sum()/180))
    # An optional same-view reference can corroborate *observed* additional
    # small apertures at expected sites, but cannot paint in hidden holes.
    rr='No reference'
    if reference is not None:
        rr=reference_status(im,pts[include]/scale,p/scale,reference)
        if rr.startswith('Reference geometrically'):
            ratio=np.array([W/reference.image.width,H/reference.image.height])
            rp=reference.geometry.holes*ratio*scale
            dd0,ii0=cKDTree(rp).query(pts[include]);ok=dd0<.40*p
            delta=np.median(pts[include][ok]-rp[ii0[ok]],axis=0)
            dd1,_=cKDTree(rp+delta).query(pts)
            med=float(np.median(stats[ids[include],4]))
            additional=(~include)&(dd1<.15*p)&(stats[ids,4]>=.60*med)&(stats[ids,4]<=1.40*med)
            # Neutral, similarly shaped existing dark connected components only.
            pix=np.rint(pts).astype(int);pix[:,0]=np.clip(pix[:,0],0,a.shape[1]-1);pix[:,1]=np.clip(pix[:,1],0,a.shape[0]-1)
            additional &= sat[pix[:,1],pix[:,0]]<64
            include|=additional
            if additional.sum():rr+=f'; {int(additional.sum())} extra observed apertures'
    mask=np.isin(lab,ids[include])
    # Only connected observed aperture pixels, not a generated lattice stencil.
    # For a small true component that resembles a hole, a reference can corroborate
    # geometry but never authorise suppression of a larger/coloured body.
    links=[];edges=set()
    for i,j in zip(rows,dest):
        if include[i] and include[j]:
            key=tuple(sorted((int(i),int(j))))
            if key not in edges:links.append((tuple(pts[i]/scale),tuple(pts[j]/scale)));edges.add(key)
    from grid_recovery import recover
    extra,extra_links,extra_mask=recover(a,g,bg,pts[include],stats[ids[include],4],R,px,py,mask)
    mask|=extra_mask
    links.extend((tuple(np.array(u)/scale),tuple(np.array(v)/scale)) for u,v in extra_links)
    rails,rm=_rail_lines(a,pts[include],R,p,0)
    gaps=_gap_traces(pts[include],R,px,py)
    # Rail traces are shown but only their measured thin coloured pixels enter mask.
    mask|=rm
    return BoardMap(im.size,np.vstack((pts[include],extra))/scale,links,[(tuple(np.array(a)/scale),tuple(np.array(b)/scale),c) for a,b,c in rails],[(tuple(np.array(a)/scale),tuple(np.array(b)/scale)) for a,b in gaps],mask,fg,p/scale,math.degrees(th),qual,rr,len(extra))

@dataclass
class Reference:
    image:Image.Image
    geometry:BoardMap

def build(im,reference=None):
    best=_build(im,reference)
    # Texture around the board can overwhelm small-aperture candidates. Retry
    # with stricter minimum diameter only when the first map is weak.
    if not best.valid or len(best.holes)<180:
        for n,colored in ((4,False),(6,False),(4,True)):
            other=_build(im,reference,n,colored)
            if other.valid and len(other.holes)>len(best.holes)*1.1:best=other
    if reference is not None and not best.valid:best.reference="Reference not applied: insufficient current grid evidence"
    return best

def reference_status(current,holes,pitch,reference):
    """Optional fixed-view reference validation. Never subtract an image or erase a part.
    Registration here is only for corroboration; current observed geometry is authoritative.
    """
    if not reference.geometry.valid:return 'Reference not mapped'
    # Compare matched sites at same or proportional resolution using a strict,
    # bounded translation. Reject ambiguous moved/rotated reference rather than
    # extrapolating occluded pin positions.
    W,H=current.size;rw,rh=reference.image.size
    if abs(W/H-rw/rh)>.025:return 'Reference rejected: aspect changed'
    ratio=np.array([W/rw,H/rh]);rpts=reference.geometry.holes*ratio
    if abs(reference.geometry.pitch*ratio.mean()-pitch)>.18*pitch:return 'Reference rejected: scale changed'
    d,idx=cKDTree(rpts).query(holes)
    match=d<.40*pitch
    if match.sum()<24:return 'Reference rejected: insufficient overlap'
    delta=np.median(holes[match]-rpts[idx[match]],axis=0)
    if np.linalg.norm(delta)>.35*pitch:return 'Reference rejected: camera moved'
    d,_=cKDTree(rpts+delta).query(holes)
    count=int((d<.24*pitch).sum())
    if count<24 or count/len(holes)<.70:return 'Reference rejected: grid mismatch'
    return f'Reference geometrically corroborated: {count} visible holes (current pixels only)'
