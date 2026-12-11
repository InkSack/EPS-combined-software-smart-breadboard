"""Fit patch-token foreground and bounding geometry models. Synthetic and attributed existing photos."""
import sys,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from PIL import Image
from neural import tensor
from patch_locator import centers,patch_features,candidates
from training.render_packages import scene
from scene import overlap
ROOT=Path(__file__).resolve().parents[1]
def main():
    from tools.native_ort_check import Session
    rng=random.Random(120822);enc=Session(ROOT/'models/dinov2_small_quantized.onnx')
    rows=[]
    for i in range(280):
        im,labels=scene(120000+i,384);rows.append((im,[b[1:] for b in labels],i>=240,'synthetic',True))
    photos=json.loads((ROOT/'research/v11_photos/manifest.json').read_text())
    for row in photos:
        if row['category']!='board':continue
        im=Image.open(ROOT/'research/v11_photos'/row['file']).convert('RGB')
        boxes=[b for c,b in row['annotations'] if b is not None and c!='Other']
        # Real board annotations are incomplete. Do not treat unannotated pixels as hard negatives.
        for b in boxes:
            size=max(100, min(380,round(max(b[2]-b[0],b[3]-b[1])*rng.uniform(4,8))))
            x=max(0,min(im.width-size,(b[0]+b[2]-size)//2+rng.randint(-size//6,size//6)))
            y=max(0,min(im.height-size,(b[1]+b[3]-size)//2+rng.randint(-size//6,size//6)))
            r=min(im.width,x+size);t=min(im.height,y+size)
            labs=[(a-x,b-y,c-x,d-y) for a,b,c,d in boxes if x<=a<c<=r and y<=b<d<=t]
            rows.append((im.crop((x,y,r,t)),labs,row['split']=='val','real board tile',False))
    xx=[];yy=[];rr=[];vv=[];ss=[]
    for start in range(0,len(rows),8):
        group=rows[start:start+8];z=patch_features(enc.run(tensor([r[0] for r in group])))
        for i,(im,boxes,val,src,neg) in enumerate(group):
            w,h=im.size;pc=centers(w,h)
            # inside body rectangle (or nearest patch center for very small parts)
            target=np.zeros(256,np.int8); reg=np.zeros((256,4),np.float32);dist=np.full(256,np.inf)
            if not neg:target[:]=-1
            for x,y,r,b in boxes:
                a=np.array([x/w,y/h,r/w,b/h]);cx,cy=(a[:2]+a[2:])/2; bw,bh=a[2:]-a[:2]
                d=((pc[:,0]-cx)/max(.025,bw))**2+((pc[:,1]-cy)/max(.025,bh))**2
                inside=(np.abs(pc[:,0]-cx)<=max(.025,bw*.47))&(np.abs(pc[:,1]-cy)<=max(.025,bh*.47))
                inside[np.argmin(d)]=True
                m=inside&(d<dist);dist[m]=d[m];target[m]=1
                reg[m]=np.column_stack((cx-pc[m,0],cy-pc[m,1],np.full(m.sum(),np.log(max(.008,bw))),np.full(m.sum(),np.log(max(.008,bh)))))
            usable=(target>=0)&(pc[:,0]>0)&(pc[:,0]<1)&(pc[:,1]>0)&(pc[:,1]<1)
            xx.append(z[i,usable]);yy.append(target[usable]);rr.append(reg[usable]);vv.extend([val]*sum(usable));ss.extend([src]*sum(usable))
        if start%80==0:print('patch embedded',start,len(rows),flush=True)
    x=np.concatenate(xx);y=np.concatenate(yy);r=np.concatenate(rr);v=np.array(vv);src=np.array(ss)
    weight=np.where(src[~v]=='real board tile',2.5,1.)
    lr=LogisticRegression(C=8,max_iter=350,class_weight='balanced').fit(x[~v],y[~v],sample_weight=weight)
    p=(~v)&(y==1);rg=Ridge(alpha=.65).fit(x[p],r[p],sample_weight=np.where(src[p]=='real board tile',2.5,1.))
    head={'weight':lr.coef_.reshape(-1).astype(np.float32),'bias':lr.intercept_.astype(np.float32),'reg_weight':rg.coef_.astype(np.float32),'reg_bias':rg.intercept_.astype(np.float32)}
    np.savez_compressed(ROOT/'models/patch_locator_v12.npz',**head)
    hits=total=cnt=0;detail={}
    for domain in ('synthetic','real board tile'):
        group=[a for a in rows if a[2] and a[3]==domain];hh=tt=nn=0
        for i in range(0,len(group),8):
            for im,boxes,*_ in group[i:i+8]:
                pred=candidates(enc,head,[im],[(0,0,*im.size)])
                tt+=len(boxes);nn+=len(pred);hh+=sum(any(overlap(b,p[1])[0]>=.3 for p in pred) for b in boxes)
        detail[domain]={'tiles':len(group),'annotated_bodies':tt,'proposal_hits_iou_0_3':hh,'proposals':nn}
    info={'synthetic_tiles_train':240,'synthetic_tiles_test':40,'real_tiles_train':sum(not p[2] and p[3]=='real board tile' for p in rows),'real_tiles_test':sum(p[2] and p[3]=='real board tile' for p in rows),'training_tokens':int((~v).sum()),'heldout_tokens':int(v.sum()),'validation':detail,'note':'Box proposal recall at IoU 0.3; not final detection/classification accuracy; real boards annotations incomplete.'}
    (ROOT/'research/V12_patch_training.json').write_text(json.dumps(info,indent=2));print(info,flush=True)
if __name__=='__main__':main()
