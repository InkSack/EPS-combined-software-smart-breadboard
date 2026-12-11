"""Independent colour, texture and aspect descriptors, not proof of electrical identity."""
import numpy as np
from PIL import Image
def shape(im):
    a=np.asarray(im.convert('RGB').resize((48,48),Image.Resampling.BILINEAR),dtype=np.float32)/255
    g=a.mean(2);sat=a.max(2)-a.min(2)
    out=[np.log(max(im.width,im.height)/max(1,min(im.size))),float(g.mean()),float(g.std()),float(sat.mean()),float(sat.std())]
    for x in (g,sat,*a.transpose(2,0,1)):
        out.extend(np.histogram(x,bins=10,range=(0,1))[0]/x.size)
        out.extend(np.quantile(x,[.1,.25,.5,.75,.9]))
    gx=np.diff(g,axis=1,append=g[:,-1:]);gy=np.diff(g,axis=0,append=g[-1:]);mag=np.hypot(gx,gy)
    angle=np.mod(np.arctan2(gy,gx),np.pi)
    out.extend(np.histogram(angle,bins=9,range=(0,np.pi),weights=mag)[0]/max(.001,mag.sum()))
    for yy in range(0,48,16):
        for xx in range(0,48,16):
            q=g[yy:yy+16,xx:xx+16];v=sat[yy:yy+16,xx:xx+16]
            out.extend([q.mean(),q.std(),v.mean(),mag[yy:yy+16,xx:xx+16].mean()])
    return np.array(out,np.float32)
def shapes(images):return np.stack([shape(im) for im in images])
