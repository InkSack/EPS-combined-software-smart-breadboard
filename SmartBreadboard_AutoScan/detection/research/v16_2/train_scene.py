"""Train scene gate with actual proposal crops. Phone is development, not holdout."""
import sys,json,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from PIL import Image,ImageEnhance,ImageFilter
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from component_model_v162 import ComponentModel,encode_forest,predict_forest
from scene_rank_v162 import proposals,extract
from board_map import build
from board_registration import register,Profile,suggest_profile
from scene import overlap
M=ComponentModel();data=[]
p=ROOT/'research/v11_photos'
man=json.load(open(p/'manifest.json'))
dev=ROOT/'research/v16_2/phone_development.jpeg'
if not dev.exists():shutil.copy(next((ROOT.parent/'upload').glob('WhatsApp*')),dev)
phone=[('LED',[369,314,411,359]),('Electrolytic capacitor',[323,351,361,407]),('Electrolytic capacitor',[234,398,272,450]),('Resistor',[353,477,370,514]),('Unspecified dipped component',[314,545,329,577]),('Unspecified dipped component',[245,747,316,795]),('LED',[407,794,446,829])]
json.dump(phone,open(dev.with_suffix('.json'),'w'),indent=2)
empty={'board_04.jpg':30,'board_05.jpg':63,'board_08.jpg':63,'board_10.jpg':30,'board_12.jpg':17,'board_14.jpg':30,'board_16.jpg':17}
def add(im,ann,group,sp,complete,profile=None,reg=None):
    if reg is None:
        obs=build(im).holes
        reg=register(im,Profile(profile,3,'known'),obs) if profile else suggest_profile(im,obs)
    if not reg.valid:print(group,'no fit',reg.reason,flush=True);return
    cs=proposals(im,reg);X,a,b=extract(im,cs,M)
    records=[]
    for i,c in enumerate(cs):
        if ann:
            best=max(range(len(ann)),key=lambda j:overlap(c.box,ann[j][1])[0])
            cl,bb=ann[best];iou,contain=overlap(c.box,bb)
            if iou>=.47:label='body';cls=cl
            elif iou>=.10:continue # partial or merged ambiguous proposal
            elif complete:label='background';cls=''
            else:continue
        else:label='background';cls=''
        data.append((X[i],label,cls,group,sp,c.box));records.append((label,cls))
    print(group,'fit',reg.profile.columns,'proposals',len(cs),'used',len(records),'body',sum(x[0]=='body' for x in records),flush=True)
    return reg
im=Image.open(dev).convert('RGB')
reg=add(im,phone,'phone-development','train',True)
# Photometric changes create derivative training views (not independent scenes).
if reg:
 for i,(brightness,color) in enumerate([(0.88,.82),(1.10,1.1),(.79,1.12),(1.03,.70),(1.15,.90)]):
  image=ImageEnhance.Color(ImageEnhance.Brightness(im).enhance(brightness)).enhance(color)
  if i%2:image=image.filter(ImageFilter.GaussianBlur(.35))
  add(image,phone,'phone-development','train',True,reg=reg)
for r in man:
 if r['category']!='board':continue
 f=r['file'];sp='train' if r['split']=='train' or f=='board_03.jpg' else 'test';ann=[] if f in empty else r['annotations']
 if f in empty or f in ('board_00.jpg','board_11.jpg','board_15.jpg','board_03.jpg','board_18.jpg'):
  add(Image.open(p/f).convert('RGB'),ann,f,sp,f in empty or f=='board_03.jpg',empty.get(f))
# Additional known-layout scenes provide varied mounted families, blue/black
# boards, curved pins, partly obscured apertures and modelled camera noise.
sys.path.insert(0,str(ROOT/'research/v16_1'))
from realistic_scenes import scene
for k in range(48):
 seed=28100+k;kind=['axial','radial','triple','dip'][(k//3)%4];stress=['normal','bent','clutter','loose','registration','lowcontrast'][k%6]
 im,r,rs,truth,visible=scene(seed,kind,stress)
 # Fixture grid supplies ground-truth geometry, not independent aperture
 # evidence. Only points outside body occlusion are available to suppress.
 box=rs[0].box;pts=r.candidates
 mask=~((pts[:,0]>=box[0])&(pts[:,0]<=box[2])&(pts[:,1]>=box[1])&(pts[:,1]<=box[3]));r.candidates=pts[mask]
 add(im,[(rs[0].label,rs[0].box)],f'simulated-scene-{seed}','train' if k<36 else 'test',True,reg=r)
X=np.stack([a[0] for a in data]);Y=np.array([a[1] for a in data]);L=np.array([a[2] for a in data]);G=np.array([a[3] for a in data]);T=np.array([a[4]=='train' for a in data])
out={}
w=np.array([2.6 if g=='phone-development' else 1.4 if g=='board_03.jpg' else .8 if g.startswith('simulated') else 1 for g in G])
m=ExtraTreesClassifier(n_estimators=180,max_depth=12,min_samples_leaf=1,max_features=.9,random_state=162,n_jobs=4,class_weight='balanced').fit(X[T,:44],Y[T],sample_weight=w[T])
encode_forest(m,'object_',out)
# Supplement real contextual positive proposals with original appearance
# features as a class prior. Scene head sees clear phone labels, but no
# ambiguous ground-truth class forced for dipped packages.
t=T&(Y=='body')
m=ExtraTreesClassifier(n_estimators=160,max_depth=14,min_samples_leaf=1,max_features=.80,random_state=163,n_jobs=4,class_weight='balanced').fit(X[t],L[t],sample_weight=w[t])
encode_forest(m,'scene_',out)
np.savez_compressed(ROOT/'models/scene_rank_v162.npz',**out)
prob=predict_forest(X[:,:44],out,'object_')[:,list(out['object_classes']).index('body')]
report={'training_proposals':int(T.sum()),'training_groups':sorted(set(G[T])),'training_body_proposals':int(t.sum()),'test_proposals':int((~T).sum()),'scene_labels':out['scene_classes'].tolist(),'group_results':{}}
for g in sorted(set(G)):
 q=G==g;report['group_results'][g]={'count':int(q.sum()),'positives':int((q&(Y=='body')).sum()),'selected':int((q&(prob>=.50)).sum()),'selected_negatives':int((q&(prob>=.50)&(Y=='background')).sum())}
json.dump(report,open(ROOT/'research/v16_2/scene_training.json','w'),indent=2)
print(json.dumps(report,indent=2),flush=True)
