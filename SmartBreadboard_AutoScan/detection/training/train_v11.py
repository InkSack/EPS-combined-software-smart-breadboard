"""Offline V11 training. Chand CC0 and curated Commons photographs, old atlas,
old mounted crops, independent synthetic board scenes. Source groups split before augmentation.
"""
import sys,json,io,random,collections,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageEnhance,ImageFilter
from sklearn.linear_model import LogisticRegression
from neural import tensor,features,softmax,CPUModel
from shape_features import shapes
from training.train_board_adaptation import atlas,real_crops,board,add_sprite,alias
from training.train_camera_adapter import camera,padding
from training.render_packages import package,body_leads
ROOT=Path(__file__).resolve().parents[1];R=random.Random(11407)
D=Path(sys.argv[1]);classes=sorted(np.load(ROOT/'models/classifier.npz')['classes'].tolist()+['Crystal / resonator','DIP switch','Resistor network'])
mp={c:c for c in classes if c!='Other'}
mp.update({'DIP integrated circuit':'IC','Transistor / TO-92':'Transistor','TO-220 semiconductor':'TO-220 package','Push button':'Switch','Pin header':'Header','Crystal / resonator':'Crystal'})
data=[];labels=[];group=[];source=[];held=[]
def add(im,c,g,s,v=False):
    if c in classes and min(im.size)>=5:
        data.append(im.convert('RGB'));labels.append(c);group.append(g);source.append(s);held.append(v)
def angles(im):
    return im.rotate(R.choice([90,180,270])+R.uniform(-20,20),Image.Resampling.BICUBIC,expand=True,fillcolor=tuple(np.asarray(im)[0,0]))
def single(im,c,g,s,v):
    add(im,c,g,s,v);add(camera(angles(im)),c,g,s+' simulated',v)
def main():
    # All original images (not counting the grayscale copies of the same pictures).
    zf=zipfile.ZipFile(D/'Colour1.zip');names=[n for n in zf.namelist() if n.lower().endswith('.png')]
    mapping={'1':'Electrolytic capacitor','2':'Potentiometer','3':'TO-220 semiconductor'}
    for k,c in mapping.items():
        rows=sorted([n for n in names if n.split('/')[-2]==k])
        for i,n in enumerate(rows):
            im=Image.open(io.BytesIO(zf.read(n))).convert('RGB')
            # Chronological blocks; underlying specimen IDs unavailable.
            add(im,c,n,'Chand original',i>=len(rows)-100)
            if i%6==0:add(camera(angles(im)),c,n,'Chand simulated',i>=len(rows)-100)
    rows=json.loads((ROOT/'research/v11_photos/manifest.json').read_text())
    for row in rows:
        im=Image.open(ROOT/'research/v11_photos'/row['file']).convert('RGB')
        for i,(c,b) in enumerate(row['annotations']):
            crop=im.crop(tuple(b)) if b else im
            single(crop,c,row['file']+':'+str(i),'Commons mounted' if row['category']=='board' else 'Commons original',row['split']=='val')
    ar=list(atlas());by=collections.defaultdict(list)
    for _,c,g in ar:
        if g not in by[c]:by[c].append(g)
    val={v[-1] for v in by.values() if len(v)>4}
    for im,c,g in ar:single(im,c,g,'prior atlas',g in val)
    for im,c,g in real_crops():single(im,c,g,'prior mounted',False)
    # Stratified synthetic body scenes (each class 100 specimens / orientations).
    for c,k in mp.items():
        for i in range(100):
            im,p=board();spr,w,h,lead=package(R,k)
            # Variable apparent pitch, foreshortened package and rotations.
            fac=R.uniform(.72,1.10);w=max(5,round(w*p*fac));h=max(5,round(h*p*R.uniform(.60,1.12)))
            a=R.choice([0,0,90,180,270])+R.uniform(-42,42)
            spr=spr.resize((w,h),Image.Resampling.LANCZOS).rotate(a,Image.Resampling.BICUBIC,expand=True)
            x,y=im.width//2,im.height//2
            body_leads(ImageDraw.Draw(im),R,x,y,w,h,a,lead,p)
            b=add_sprite(im,spr,(x,y));im=ImageEnhance.Brightness(im).enhance(R.uniform(.67,1.18))
            v=i>=85;g=f'synthetic:{c}:{i}'
            add(im.crop(b),c,g,'synthetic mounted',v)
            add(camera(im.crop(padding(im,b,max(2,round(p*.22))))),c,g,'synthetic mounted simulated',v)
    # Negatives: real empty boards, synthetic wires, shadows, empty holes, mixed context.
    for i in range(320):
        im,p=board();x=R.randrange(0,im.width-4*p);y=R.randrange(0,im.height-3*p)
        b=(x,y,x+R.randint(p,4*p),y+R.randint(p,3*p))
        add(camera(im.crop(b)),'Other','negative:'+str(i),'synthetic negative',i>=270)
    print('Embedding',len(data),collections.Counter(source),flush=True)
    enc=(__import__('tools.native_ort_check',fromlist=['Session']).Session if '--native' in sys.argv else CPUModel)(ROOT/'models/dinov2_small_quantized.onnx')
    z=[];sh=[]
    for i in range(0,len(data),8):
        batch=data[i:i+8];z.append(features(enc.run(tensor(batch))));sh.append(shapes(batch))
        if i%160==0:print('Embedded',i,'/',len(data),flush=True)
    z=np.concatenate(z);sh=np.concatenate(sh);y=np.array(labels);v=np.array(held);src=np.array(source)
    np.savez_compressed(D/'v11_embeddings.npz',z=z,sh=sh,y=y,v=v,src=src,group=np.array(group))
    train(z,sh,y,v,src)
def train(z,sh,y,v,src):
    print('Fitting heads',flush=True)
    # Balance classes and avoid over-weighting Chand's many closely related views.
    n=collections.Counter(y[~v]);weight=np.array([min(4.,max(.25,250/n[c])) for c in y[~v]])
    lr=LogisticRegression(C=6,max_iter=700).fit(z[~v],y[~v],sample_weight=weight)
    assert list(lr.classes_)==classes
    obj=LogisticRegression(C=3,max_iter=500,class_weight='balanced').fit(z[~v],y[~v]!='Other')
    mean=sh[~v].mean(0);std=np.maximum(sh[~v].std(0),.015)
    sl=LogisticRegression(C=.14,max_iter=600).fit((sh[~v]-mean)/std,y[~v],sample_weight=weight)
    # Reference bank uses bounded selection per class & data domain.
    refs=[];ids=[];rng=np.random.default_rng(117)
    for i,c in enumerate(classes):
        for typ in sorted(set(src)):
            ix=np.flatnonzero((~v)&(y==c)&(src==typ))
            if len(ix):
                ix=rng.choice(ix,min(len(ix),32),replace=False);refs.extend(z[ix]);ids.extend([i]*len(ix))
    refs=np.asarray(refs,np.float32);ids=np.asarray(ids)
    def rprobs(a):
        sim=a@refs.T*.5;rs=[]
        for i in range(len(classes)):
            m=sim[:,ids==i];k=min(3,m.shape[1]);rs.append(np.partition(m,-k,axis=1)[:,-k:].mean(1))
        return softmax(np.column_stack(rs)*30)
    p=softmax(z[v]@lr.coef_.T+lr.intercept_);sp=softmax(((sh[v]-mean)/std)@sl.coef_.T+sl.intercept_);rp=rprobs(z[v])
    old=np.load(ROOT/'models/camera_adapter.npz');oldclasses=old['classes'].tolist();oldp=softmax(z[v]@old['weights'].T+old['bias'])
    op=np.zeros_like(p);op[:,[classes.index(c) for c in oldclasses]]=oldp
    mixed=.72*p+.12*op+.07*sp+.09*rp
    pred=np.array(classes)[mixed.argmax(1)];base=np.array(oldclasses)[oldp.argmax(1)]
    np.savez_compressed(ROOT/'models/ensemble_v11.npz',classes=np.array(classes),weights=lr.coef_.astype(np.float32),bias=lr.intercept_.astype(np.float32),object_weights=obj.coef_.astype(np.float32),object_bias=obj.intercept_.astype(np.float32),shape_weights=sl.coef_.astype(np.float32),shape_bias=sl.intercept_.astype(np.float32),shape_mean=mean,shape_std=std,refs=refs,indices=ids)
    report={'train_views':int((~v).sum()),'validation_views':int(v.sum()),'counts_by_source':dict(collections.Counter(src.tolist())),'new_reference_vectors':len(refs),'train_by_class':dict(collections.Counter(y[~v].tolist())),'validation_by_source':{},'validation_by_class':{},'note':'Crop top-1, not detection recall. Chand split by contiguous view blocks, not independent specimen; reused atlas and synthetic views not real camera evidence.'}
    for s in sorted(set(src[v])):
        m=src[v]==s;common=m&np.isin(y[v],oldclasses)
        report['validation_by_source'][s]={'n':int(m.sum()),'v11_correct':int((pred[m]==y[v][m]).sum()),'v10_common_n':int(common.sum()),'v10_common_correct':int((base[common]==y[v][common]).sum())}
    for c in classes:
        m=y[v]==c;report['validation_by_class'][c]={'n':int(m.sum()),'correct':int((pred[m]==y[v][m]).sum())}
    report['validation_objectness_accuracy']=float((obj.predict(z[v])==(y[v]!='Other')).mean())
    (ROOT/'research/V11_training.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
