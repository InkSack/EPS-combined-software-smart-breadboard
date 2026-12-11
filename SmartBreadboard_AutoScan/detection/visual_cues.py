"""Independent, local colour/texture/package-shape evidence for close lookalikes.
No learned encoder, internet requests or telemetry. Does not alter source pixels.
"""
import numpy as np
import cv2
from PIL import Image
from shape_features import shape

GROUPS=(('Diode','Fuse','Inductor','Resistor','Thermistor'),
        ('Ceramic capacitor','Electrolytic capacitor','Film capacitor','LED','Photoresistor'),
        ('DIP integrated circuit','DIP switch','IC socket','Pin header','Resistor network'),
        ('Bridge rectifier','DIP integrated circuit','Diode','TO-220 semiconductor','Transistor / TO-92'),
        ('DIP switch','Pin header','Potentiometer','Push button','Rocker switch'),
        ('Buzzer','Crystal / resonator','Electrolytic capacitor','Fuse','Inductor'))

def softmax(x):
    e=np.exp(x-np.max(x,axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-7)

def _hist(a,n,lo,hi,weights=None):
    a=np.asarray(a).ravel();h=np.histogram(a,n,(lo,hi),weights=None if weights is None else np.asarray(weights).ravel())[0]
    return h/max(1e-6,h.sum())

def features(im):
    """Continuous evidence: colour, chroma, glints, edges, texture, body profile.
    Rotation 0/180 pooled; long axis horizontal, not a claim about end polarity.
    """
    im=im.convert('RGB')
    if im.height>im.width:im=im.transpose(Image.Transpose.ROTATE_90)
    a=np.asarray(im.resize((96,64),Image.Resampling.LANCZOS),np.float32)/255.
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV);s=hsv[:,:,1]
    # Prefer central body to surrounding board; local appearance only, never
    # erase a lead or modify the DINO inputs.
    border=np.concatenate((a[:5].reshape(-1,3),a[-5:].reshape(-1,3),a[:,:5].reshape(-1,3),a[:,-5:].reshape(-1,3)))
    col=np.median(border,axis=0)
    yy,xx=np.mgrid[:64,:96];center=np.exp(-((xx-47.5)/42)**2-((yy-31.5)/26)**2)
    contrast=np.linalg.norm(a-col,axis=2)
    weight=center*(.22+np.clip(contrast*2+s*.35,0,1))
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
    mag=np.hypot(gx,gy)
    f=[np.log(max(im.size)/max(1,min(im.size))),float(np.mean(contrast)),float(np.mean(g)),float(np.std(g)),float(np.mean(s)),float(np.std(s))]
    for v,n,lo,hi,ww in [(hsv[:,:,0],18,0,360,weight*s),(s,12,0,1,weight),(g,12,0,1,weight),
        (a[:,:,0]-a[:,:,2],12,-1,1,weight),(a[:,:,1]-a[:,:,2],12,-1,1,weight),(mag,12,0,2,weight)]:
        f.extend(_hist(v,n,lo,hi,ww))
    # Brightness/chroma, shiny metal and coloured/dark components.
    for mask in (g>.82,g<.18,s>.55,(g>.69)&(s<.18),(s>.22)&(hsv[:,:,0]<25)):
        f.append(float(np.sum(weight*mask)/weight.sum()))
    # Longitudinal band and edge profile, invariant under 180 degree reversal.
    # Distinguishes several repeated resistor bands from single diode stripe.
    profile=(g*weight).sum(0)/np.maximum(weight.sum(0),1e-7)
    chroma=(s*weight).sum(0)/np.maximum(weight.sum(0),1e-7)
    for v in (profile,chroma):
        v=cv2.GaussianBlur(v.reshape(1,-1),(5,1),0).ravel()
        d=np.abs(np.diff(v))
        f.extend([np.std(v),np.mean(d),np.max(d),np.percentile(d,90),float(np.count_nonzero((d[1:-1]>d[:-2])&(d[1:-1]>=d[2:])&(d[1:-1]>.014)))/12])
        bins=v.reshape(12,8).mean(1)
        f.extend((bins+bins[::-1])*.5)
    # Mirror-pooled HOG evidence: straight pins vs rounded body, texture.
    ang=np.mod(np.arctan2(gy,gx),np.pi)
    for y in range(0,64,16):
      for x in range(0,96,24):
        q=_hist(ang[y:y+16,x:x+24],9,0,np.pi,mag[y:y+16,x:x+24])
        yy0=48-y;xx0=72-x
        r=_hist(ang[yy0:yy0+16,xx0:xx0+24],9,0,np.pi,mag[yy0:yy0+16,xx0:xx0+24])
        f.extend((q+r)*.5)
    # Local binary patterns produce texture cues without a neural runtime.
    c=g[1:-1,1:-1];lb=np.zeros(c.shape,np.int32)
    for k,(dy,dx) in enumerate(((-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1))):
        lb|=(g[1+dy:63+dy,1+dx:95+dx]>=c).astype(np.int32)<<k
    f.extend(_hist(lb,32,0,256))
    # Existing handcrafted descriptor as a complementary cue.
    f.extend((shape(im)+shape(im.transpose(Image.Transpose.ROTATE_180)))*.5)
    return np.array(f,np.float32)

def compare(x,f,k):
    mean=f[f'mean{k}'];std=f[f'std{k}'];v=np.clip((x-mean)/std,-6,6)
    p=softmax(v@f[f'weights{k}'].T+f[f'bias{k}'])
    sim=unit(v)@f[f'prototypes{k}'].T
    ks=[]
    for i in range(p.shape[1]):
        m=sim[:,f[f'indices{k}']==i];n=min(3,m.shape[1]);ks.append(np.partition(m,-n,axis=1)[:,-n:].mean(1))
    similarity=np.column_stack(ks);q=softmax(similarity*12)
    return .72*p+.28*q,p,q,similarity

def refine_probabilities(prob,images,classes,f):
    out=prob.copy();processed=np.zeros(len(prob),bool)
    for k,group in enumerate(GROUPS):
        if not bool(f[f'enabled{k}']):continue
        ids=np.array([classes.index(c) for c in group])
        top=np.argsort(prob,axis=1)[:,-2:];mass=prob[:,ids].sum(1)
        ix=np.flatnonzero(~processed & np.isin(top,ids).all(1)&(mass>.52)&(prob.max(1)<.83)&((np.sort(prob,axis=1)[:,-1]-np.sort(prob,axis=1)[:,-2])<.34))
        if not len(ix):continue
        x=np.stack([features(images[i]) for i in ix]);a,p,q,sim=compare(x,f,k)
        order=np.argsort(a,axis=1);first,second=order[:,-1],order[:,-2]
        j=np.arange(len(ix))
        ok=(p.argmax(1)==q.argmax(1))&(a[j,first]>.60)&((a[j,first]-a[j,second])>.25)&(sim[j,first]>.38)
        # Restrict authority to the same two competing neural classes.
        ok&=np.array([ids[t] in top[i] for t,i in zip(first,ix)])
        if not ok.any():continue
        ix=ix[ok];r=prob[np.ix_(ix,ids)];m=mass[ix,None]
        out[np.ix_(ix,ids)]=.77*r+.23*m*a[ok]
        processed[ix]=True
    return out
