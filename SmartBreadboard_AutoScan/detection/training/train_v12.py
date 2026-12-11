"""Train V12 from attributed real image crops, original-train-only replay and new simulations."""
import sys,random,io,zipfile,collections,csv,gzip,json,hashlib,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neural import tensor,features,softmax
from v12_head import combine
from shape_features import shapes
from training.train_board_adaptation import board,add_sprite
from training.train_camera_adapter import camera,padding
from training.render_packages import package,body_leads
from PIL import Image,ImageDraw,ImageEnhance
from sklearn.linear_model import LogisticRegression
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=Path(sys.argv[1]);R=random.Random(124251)
f={k:v for k,v in np.load(ROOT/'models/ensemble_v11.npz').items()}
classes=f['classes'].tolist()
rows=[];photo_meta=[]
def add(im,c,g,s,h):
    if c in classes and min(im.size)>=6:rows.append((im.convert('RGB'),c,g,s,h))
def split(g):return int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%5==0
def crop(im,b):
    x,y,w,h=b;return (max(0,round((x-w/2)*im.width)),max(0,round((y-h/2)*im.height)),min(im.width,round((x+w/2)*im.width)),min(im.height,round((y+h/2)*im.height)))
def ov(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
# Real resistor images: select across all value/body groups, keep groups intact.
z=zipfile.ZipFile(D/'resibee.zip');by=collections.defaultdict(list)
for n in z.namelist():
    if n.lower().endswith('.jpg'):by[str(Path(n).parent)].append(n)
for g,nn in sorted(by.items()):
    for n in R.sample(nn,min(len(nn),15)):
        add(Image.open(io.BytesIO(z.read(n))),'Resistor',g,'ResiBee real',split(g));photo_meta.append((len(rows)-1,n,None))
# MMEWaste: actual annotated objects. Ambiguous package classes excluded.
mp={0:'Diode',3:'Resistor',4:'Inductor',7:'Potentiometer'}
for p in sorted((D/'mme').glob('*.jpg')):
    im=Image.open(p).convert('RGB');n=int(re.findall(r'\d+',p.stem)[-1])
    g=p.stem.split(str(n))[0]+str(n//40)
    boxes=[(int(a[0]),crop(im,list(map(float,a[1:])))) for a in [x.split() for x in Path(str(p)+'.txt').read_text().splitlines()] if len(a)==5]
    for i,(k,b) in enumerate(boxes):
        if k not in mp or min(b[2]-b[0],b[3]-b[1])<10:continue
        area=(b[2]-b[0])*(b[3]-b[1])
        if any(ov(b,q)>.20*area for j,(_,q) in enumerate(boxes) if j!=i):continue
        add(im.crop(b),mp[k],'MME:'+g,'MMEWaste real',split('MME:'+g));photo_meta.append((len(rows)-1,p.name,list(b)))
if '--export-real' in sys.argv:
    target=ROOT/'research/V12_photo_library';target.mkdir(exist_ok=True)
    with (target/'source_manifest.csv').open('w',newline='') as out:
        wr=csv.writer(out);wr.writerow(['filename','class','split','source','source_group','original_filename','crop_in_resized_source'])
        for i,(idx,original,b) in enumerate(photo_meta):
            im,c,g,s,h=rows[idx];name=f'{i:04d}.jpg';im=im.copy();im.thumbnail((360,360));im.save(target/name,quality=92)
            wr.writerow([name,c,'test' if h else 'train',s,g,original,b])
    print('Exported',len(photo_meta),'selected original-photo crops')
    sys.exit()
# Replay original training-only images, not former validation/test.
ez=zipfile.ZipFile(D/'electro.zip');names={Path(n).name:n for n in ez.namelist() if n.lower().endswith('.jpg')}
by=collections.defaultdict(list)
with gzip.open(ROOT/'research/training_image_manifest.csv.gz','rt') as src:
    for a in csv.DictReader(src):
        if a['split']=='train' and a['source_archive']=='electro' and a['view']=='original' and Path(a['original_path_or_asset']).name in names:by[a['family']].append(a)
priority={'Diode','Fuse','LED','Film capacitor','Ceramic capacitor','Electrolytic capacitor','Inductor','Resistor'}
for c,rr in by.items():
    for a in R.sample(rr,min(len(rr),48 if c in priority else 12)):
        n=names[Path(a['original_path_or_asset']).name]
        im=Image.open(io.BytesIO(ez.read(n))).convert('RGB')
        b=json.loads(a['crop_coordinates'])
        add(im.crop(crop(im,b)) if b else im,c,Path(n).name,'ElectroCom61 original-train replay',False)
# Physically varied, rendered mounted bodies. Independent seeds from V11.
mp={c:c for c in classes if c!='Other'}
mp.update({'DIP integrated circuit':'IC','Transistor / TO-92':'Transistor','TO-220 semiconductor':'TO-220 package','Push button':'Switch','Pin header':'Header','Crystal / resonator':'Crystal'})
for c,k in mp.items():
    count=65 if c in priority else 25
    for i in range(count):
        im,p=board();spr,w,h,lead=package(R,k)
        w=max(6,round(w*p*R.uniform(.65,1.15)));h=max(6,round(h*p*R.uniform(.55,1.18)))
        a=R.uniform(0,360);spr=spr.resize((w,h),Image.Resampling.LANCZOS).rotate(a,Image.Resampling.BICUBIC,expand=True)
        x,y=im.width//2,im.height//2;body_leads(ImageDraw.Draw(im),R,x,y,w,h,a,lead,p)
        b=add_sprite(im,spr,(x,y));m=R.choice([0,.12,.24,.40]);b=padding(im,b,max(0,round(p*m)))
        part=im.crop(b);part=camera(part) if i%2==0 else ImageEnhance.Brightness(part).enhance(R.uniform(.70,1.20))
        add(part,c,f'v12-render:{c}:{i}','simulated mounted',i>=count-5)
for i in range(180):
    im,p=board();x=R.randrange(im.width-4*p);y=R.randrange(im.height-3*p)
    add(camera(im.crop((x,y,x+R.randint(p,4*p),y+R.randint(p,3*p)))),'Other',f'v12-negative:{i}','simulated board negatives',i>=155)
print('Embedding',len(rows),collections.Counter(r[3] for r in rows),flush=True)
# Manifest and photo contact sheet (CC BY sources with credit in report).
with gzip.open(ROOT/'research/V12_sample_manifest.csv.gz','wt') as out:
    wr=csv.writer(out);wr.writerow(['class','source_group','source','split']);wr.writerows((c,g,s,'test' if h else 'train') for _,c,g,s,h in rows)
sheet=Image.new('RGB',(1000,770),'#ececec');dr=ImageDraw.Draw(sheet)
for j,s in enumerate(['MMEWaste real','ResiBee real','ElectroCom61 original-train replay','simulated mounted']):
    dr.text((12,j*190+4),s,fill='black');rs=[r for r in rows if r[3]==s];chosen=[]
    for c in sorted({r[1] for r in rs}):
        chosen.append(next(r for r in rs if r[1]==c))
    chosen=(chosen+R.sample(rs,min(len(rs),7)))[:7]
    for i,(img,c,g,_,_) in enumerate(chosen):
        img=img.copy();img.thumbnail((132,125));x=10+i*141;y=j*190+25;sheet.paste(img,(x+(132-img.width)//2,y));dr.text((x,y+130),c[:22],fill='black')
sheet.save(ROOT/'research/V12_atlas_new_samples.jpg',quality=92)
eval_only='--eval-only' in sys.argv
if eval_only:rows=[r for r in rows if r[4]]
from tools.native_ort_check import Session
enc=Session(ROOT/'models/dinov2_small_quantized.onnx')
zz=[];ss=[]
for i in range(0,len(rows),8):
    batch=[r[0] for r in rows[i:i+8]];zz.append(features(enc.run(tensor(batch))));ss.append(shapes(batch))
    if i%160==0:print('Embedded',i,flush=True)
z=np.concatenate(zz);sh=np.concatenate(ss);y=np.array([r[1] for r in rows]);v=np.array([r[4] for r in rows]);src=np.array([r[3] for r in rows])
if eval_only:
    head={k:v for k,v in np.load(ROOT/'models/ensemble_v12.npz').items()}
else:
    # Rehearsal on previous model's reference bank preserves older family coverage.
    X=np.concatenate((z[~v],f['refs']));Y=np.concatenate((y[~v],np.array(classes)[f['indices']]))
    cnt=collections.Counter(Y);sample=np.array([min(3,max(.25,180/cnt[c])) for c in Y])
    lr=LogisticRegression(C=6,max_iter=500).fit(X,Y,sample_weight=sample)
    assert lr.classes_.tolist()==classes
    o=LogisticRegression(C=3,max_iter=350,class_weight='balanced').fit(X,Y!='Other')
    head={'classes':np.array(classes),'weights':lr.coef_,'bias':lr.intercept_,'object_weights':o.coef_,'object_bias':o.intercept_}
    for k,group in enumerate([['Diode','Fuse','Resistor','Inductor','Thermistor'],['LED','Ceramic capacitor','Film capacitor','Electrolytic capacitor','Photoresistor']]):
        m=np.isin(Y,group);sp=LogisticRegression(C=6,max_iter=350,class_weight='balanced').fit(X[m],Y[m]);head.update({'special_ids'+str(k):np.array([classes.index(c) for c in sp.classes_]),'special_w'+str(k):sp.coef_,'special_b'+str(k):sp.intercept_})
    # Reference set for inspection/use; learned through head, not used to inflate scores.
    ref=np.flatnonzero(~v);head.update({'new_refs':z[ref].astype(np.float16),'new_indices':np.array([classes.index(c) for c in y[ref]])})
    head={k:(a.astype(np.float32) if a.dtype==np.float64 else a) for k,a in head.items()}
    np.savez_compressed(ROOT/'models/ensemble_v12.npz',**head)
a=z[v];old=np.load(ROOT/'models/camera_adapter.npz');pr=np.zeros((len(a),len(classes)));pr[:,[classes.index(c) for c in old['classes']]]=softmax(a@old['weights'].T+old['bias'])
sim=a@f['refs'].T*.5;rs=[]
for i in range(len(classes)):
    m=sim[:,f['indices']==i];kk=min(3,m.shape[1]);rs.append(np.partition(m,-kk,axis=1)[:,-kk:].mean(1))
prev=.72*softmax(a@f['weights'].T+f['bias'])+.12*pr+.07*softmax(((sh[v]-f['shape_mean'])/f['shape_std'])@f['shape_weights'].T+f['shape_bias'])+.09*softmax(np.column_stack(rs)*30)
obj=1/(1+np.exp(-np.clip(a@f['object_weights'].reshape(-1)+f['object_bias'],-40,40)))
pp,_=combine(prev,obj,a,head)
oldpred=np.array(classes)[prev.argmax(1)];newpred=np.array(classes)[pp.argmax(1)]
report={'train_views':int((~v).sum()),'test_views':int(v.sum()),'rehearsal_vectors':len(f['refs']),'source_counts':dict(collections.Counter(src)),'train_by_source':dict(collections.Counter(src[~v])),'test_by_source':{},'test_by_class':{},'note':'Top-1 on held-out crops, not complete-board performance. ResiBee grouped by value/body folder; MMEWaste by filename block, physical specimen identity unavailable. Electro replay only original train split. Synthetic crops not real photos.'}
for field,arr in [('test_by_source',src[v]),('test_by_class',y[v])]:
    for k in sorted(set(arr)):
        m=arr==k;report[field][k]={'n':int(m.sum()),'v11_correct':int((oldpred[m]==y[v][m]).sum()),'v12_correct':int((newpred[m]==y[v][m]).sum())}
if eval_only:
    base=json.loads((ROOT/'research/V12_training.json').read_text())
    for key in ('train_views','rehearsal_vectors','source_counts','train_by_source'):report[key]=base[key]
(ROOT/('research/V12_final_crop_evaluation.json' if eval_only else 'research/V12_training.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
