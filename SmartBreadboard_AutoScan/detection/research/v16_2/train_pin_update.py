"""Refit the endpoint ranker with new extended-corridor synthetic evidence."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'research/v16_1')]
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from realistic_scenes import scene
from pin_mapping import PinMapper
from lead_trace import FEATURES
with np.load(ROOT/'research/v16_1/training_features.npz') as z:
 X=list(z['X']);Y=list(z['y']);W=list(z['weights'])
# Old weights included class balancing; normalize to raw relative weights first.
w=np.array(W);y=np.array(Y);w[y==1]=1.;W=list(w)
original=len(Y);rows=[]
for i in range(24):
 seed=29600+i;kind=['axial','radial','triple','dip'][i%4];stress=['bent','clutter','lowcontrast','loose','registration','one_missing'][i//4]
 im,r,rs,truth,visible=scene(seed,kind,stress)
 m=PinMapper(im,r,rs);poly=m.polys['C1'];e=m.candidates(rs[0],poly,poly.mean(0))
 n=0;pos=0
 for a in e:
  if 'features' not in a:continue
  y=int(a['site'] in visible[0]);X.append(a['features']);Y.append(y);W.append(1. if y else .35)
  n+=1;pos+=y
 rows.append(dict(seed=seed,kind=kind,stress=stress,features=n,positives=pos));print(seed,n,pos,flush=True)
X=np.array(X);y=np.array(Y);w=np.array(W);w[y==1]*=w[y==0].sum()/max(1,w[y==1].sum())
sc=StandardScaler().fit(X,sample_weight=w)
lr=LogisticRegression(C=.45,max_iter=1000).fit(sc.transform(X),y,sample_weight=w)
out=dict(schema='eps-v16.2-endpoint-logistic',features=list(FEATURES),mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),count=len(Y),positive=int(y.sum()),old_candidates=original,new_candidates=len(Y)-original,source='New procedural bent/occluded endpoint scenes plus existing synthetic ranker features; not calibrated on real measurements.')
(ROOT/'models/pin_rank_v162.json').write_text(json.dumps(out,indent=2))
(ROOT/'research/v16_2/pin_training.json').write_text(json.dumps(dict(model=out,scenes=rows),indent=2))
print('trained',len(Y),'new',len(Y)-original)
