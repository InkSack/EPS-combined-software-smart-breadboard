"""Supplementary difficult-family and real-board background adaptation."""
import json,sys,random,csv,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from sklearn.linear_model import LogisticRegression
from neural import NeuralModel,softmax
from training.train_camera_adapter import camera
from board_map import build
ROOT=Path(__file__).resolve().parents[1];R=random.Random(133907)
src=Path(sys.argv[1]);dest=ROOT/'research/V13_targeted_library';dest.mkdir(exist_ok=True)
# Single clearly visible body crops, no unverified bulk class assignments.
items={
0:('Fuse','ceramic-cart',[(.04,.05,.96,.95)]),
2:('Fuse','glass-fuse',[(.03,.18,.97,.92)]),
3:('Fuse','glass-standing',[(.19,.03,.80,.93)]),
4:('Fuse','glass-spring',[(.08,.28,.86,.80)]),
8:('LED','clear-blue',[(.10,.08,.91,.80)]),
15:('LED','clear-diode',[(.01,.01,.89,.89)]),
16:('LED','ir-led',[(.01,.04,.85,.88)]),
17:('LED','red-led',[(.34,.07,.66,.43)]),
19:('LED','rgb-light',[(.58,.04,.90,.66)]),
20:('LED','clear-led-upright',[(.10,.03,.90,.98)]),
25:('Ceramic capacitor','red-disc',[(.03,.18,.42,.83)]),
28:('Transistor / TO-92','bc-transistor',[(.06,.08,.93,.87)]),
29:('Transistor / TO-92','to92-multi',[(.03,.17,.17,.46),(.17,.03,.33,.34),(.55,.13,.69,.42),(.69,.08,.84,.37)]),
30:('Transistor / TO-92','to92-legs',[(.17,.04,.68,.68)]),
31:('Transistor / TO-92','to92-variety',[(.10,.02,.32,.43),(.51,.10,.85,.48),(.10,.48,.31,.76),(.68,.48,.98,.72)]),
33:('Transistor / TO-92','package-compare',[(.08,.47,.30,.75)]),
39:('Push button','tactile',[(.04,.03,.91,.87)]),
40:('Push button','smd-tactile',[(.14,.10,.88,.86)])
}
held={'glass-standing','ir-led','to92-legs','red-disc','smd-tactile'}
rows=[];manifest=[]
def add(im,c,g,s,test=False,aug=0):
 rows.append((im.convert('RGB'),c,g,s,test))
 if not test:
  for _ in range(aug):rows.append((camera(im.rotate(R.choice([0,90,180,270]),expand=True)),c,g,s+' degraded',False))
for r in json.load(open(src/'manifest.json')):
 i=int(r['file'][:3])
 if i not in items:continue
 c,g,bs=items[i];im=Image.open(src/r['file']).convert('RGB')
 for box in bs:
  b=tuple(round(v*im.size[j%2]) for j,v in enumerate(box));crop=im.crop(b);fn=f'{i:03d}_{len(manifest):03d}.jpg'
  if min(crop.size)<12:continue
  crop.save(dest/fn,quality=94);manifest.append(dict(**r,crop=fn,class_name=c,group=g,split='test' if g in held else 'train',crop_box=b))
  add(crop,c,g,'targeted new photo',g in held,3)
# Use known empty-board images only. Preserve source-level validation.
for name in ['board_04','board_05','board_08','board_10','board_12','board_14','board_16']:
 im=Image.open(ROOT/'research/v11_photos'/f'{name}.jpg').convert('RGB');m=build(im)
 if not m.valid:continue
 test=name=='board_16';pts=m.holes.tolist()
 for i,(x,y) in enumerate(R.sample(pts,min(25,len(pts)))):
  p=m.pitch;dx=R.uniform(.50,2.4)*p;dy=R.uniform(.50,2.4)*p
  b=(max(0,round(x-dx)),max(0,round(y-dy)),min(im.width,round(x+dx)),min(im.height,round(y+dy)))
  add(im.crop(b),'Other',name,'real empty grid negatives',test)
 # actual stripe crops, only observed confirmed rail locations
 for a,b,col in m.rails:
  for k in range(4):
   t=R.uniform(.12,.88);x=a[0]+t*(b[0]-a[0]);y=a[1]+t*(b[1]-a[1]);p=m.pitch
   bb=(max(0,round(x-p)),max(0,round(y-p*.45)),min(im.width,round(x+p)),min(im.height,round(y+p*.45)))
   add(im.crop(bb),'Other',name,'real rail negatives',test)
# Audit pre-existing independent real test.
lib=ROOT/'research/V12_photo_library'
for r in csv.DictReader(open(lib/'source_manifest.csv')):
 if r['split']=='test':add(Image.open(lib/r['filename']),r['class'],r['source_group'],'V12 heldout photo',True)
model=NeuralModel();classes=model.classes
print('Targeted rows',len(rows),collections.Counter(r[3] for r in rows),flush=True)
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
zz=[];pp=[];oo=[]
for i in range(0,len(rows),12):
 p,o,z=model.camera_probabilities([r[0] for r in rows[i:i+12]]);zz.append(z);pp.append(p);oo.append(o)
 if i%120==0:print('Embedded',i,flush=True)
z=np.concatenate(zz);oldp=np.concatenate(pp);oldobj=np.concatenate(oo);y=np.array([r[1] for r in rows]);v=np.array([r[4] for r in rows]);source=np.array([r[3] for r in rows])
X=[z[~v]];Y=[y[~v]]
for name,keys in [('ensemble_v11',('refs','indices')),('ensemble_v12',('new_refs','new_indices')),('ensemble_v13',('new_refs','new_indices'))]:
 f=np.load(ROOT/'models'/f'{name}.npz');X.append(f[keys[0]].astype(np.float32));Y.append(np.array(classes)[f[keys[1]]])
X=np.concatenate(X);Y=np.concatenate(Y);cnt=collections.Counter(Y)
w=np.array([min(3,max(.20,220/cnt[c])) for c in Y]);w[:(~v).sum()]*=2
lr=LogisticRegression(C=5,max_iter=350).fit(X,Y,sample_weight=w)
ob=LogisticRegression(C=3,max_iter=350,class_weight='balanced').fit(X,Y!='Other',sample_weight=w)
head={'classes':np.array(classes),'weights':lr.coef_.astype(np.float32),'bias':lr.intercept_.astype(np.float32),'object_weights':ob.coef_.astype(np.float32),'object_bias':ob.intercept_.astype(np.float32),'new_refs':z[~v].astype(np.float16),'new_indices':np.array([classes.index(c) for c in y[~v]])}
# Separate candidate, promote only if the recorded real-photo/negative test improves.
p1=oldp[v];p2=.75*p1+.25*softmax(z[v]@head['weights'].T+head['bias']);pred1=np.array(classes)[p1.argmax(1)];pred2=np.array(classes)[p2.argmax(1)]
rep={'new_real_photo_crops':len(manifest),'new_source_files':len(set(r['file'] for r in manifest)),'training_views':int((~v).sum()),'test_views':int(v.sum()),'source_counts':dict(collections.Counter(source)),'source_results':{}}
for s in sorted(set(source[v])):
 m=source[v]==s;rep['source_results'][s]={'n':int(m.sum()),'v13_base_correct':int((pred1[m]==y[v][m]).sum()),'targeted_correct':int((pred2[m]==y[v][m]).sum())}
rep['decision']='Promoted' if (pred2==y[v]).sum()>(pred1==y[v]).sum() and rep['source_results']['V12 heldout photo']['targeted_correct']>=rep['source_results']['V12 heldout photo']['v13_base_correct']-1 else 'Not promoted: no demonstrated aggregate gain'
np.savez_compressed(ROOT/'models'/('ensemble_v13_targeted.npz' if rep['decision']=='Promoted' else 'ensemble_v13_targeted_candidate.npz'),**head)
(ROOT/'research/V13_targeted_training.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2),flush=True)
with open(ROOT/'research/V13_targeted_manifest.csv','w',newline='') as fp:
 wr=csv.writer(fp);wr.writerow(['class','group','origin','split']);wr.writerows((c,g,s,'test' if h else 'train') for _,c,g,s,h in rows)
