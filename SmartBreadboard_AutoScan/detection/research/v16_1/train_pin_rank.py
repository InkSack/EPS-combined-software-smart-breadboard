"""Train a compact logistic candidate classifier on rendered endpoint labels.
Training only; runtime uses JSON weights and NumPy. No sklearn required to run.
"""
import argparse,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lead_trace import FEATURES
from pin_mapping import PinMapper
from realistic_scenes import scene
from research.v16.pin_benchmark import scene as legacy
def main():
    a=argparse.ArgumentParser();a.add_argument('--count',type=int,default=240);a.add_argument('--seed',type=int,default=14000);a.add_argument('--out',default='models/pin_rank_v16_1.json');arg=a.parse_args()
    X=[];Y=[];W=[];stats=[];out=Path(arg.out);out.unlink(missing_ok=True)
    kinds=['axial','radial','triple','dip'];stresses=['normal','bent','clutter','loose','registration','lowcontrast','one_missing','hidden']
    for i in range(arg.count):
        seed=arg.seed+i;kind=kinds[i%4];stress=stresses[(i//4)%len(stresses)]
        if i%3:
            im,reg,rs,truth,visible=scene(seed,kind,stress)
        else:
            s={'clutter':'complex','registration':'loose','lowcontrast':'normal'}.get(stress,stress)
            im,reg,rs,truth=legacy(seed,kind,s)
            visible=[truth[0] if s not in ('one_missing','hidden') else truth[0][:-1] if s=='one_missing' else []]
        m=PinMapper(im,reg,rs);ev=m.candidates(rs[0],m.polys['C1'],m.polys['C1'].mean(0))
        by={s.id:np.array(s.plane) for s in m.sites}
        targets=[by[k] for k in truth[0] if k in by]
        samples=[]
        for e in ev:
            if 'features' not in e:continue
            y=int(e['site'] in visible[0])
            dist=min((np.linalg.norm(by[e['site']]-t) for t in targets),default=3.)
            # Focus training on confusing neighbouring sites and convincing
            # false traces, not overwhelming the model with distant negatives.
            weight=1. if y or dist<1.6 or e['heuristic']>.58 else .20
            samples.append((e['features'],y,weight))
        X.extend(x for x,y,w in samples);Y.extend(y for x,y,w in samples);W.extend(w for x,y,w in samples)
        stats.append({'seed':seed,'kind':kind,'stress':stress,'candidates':len(samples),'positives':sum(y for x,y,w in samples),'true_visible':len(visible[0])})
        if i%12==0:print(i,seed,kind,stress,len(samples),sum(y for x,y,w in samples),flush=True)
    z=np.array(X);y=np.array(Y);w=np.array(W)
    w[y==1]*=w[y==0].sum()/max(1,w[y==1].sum())
    s=StandardScaler().fit(z,sample_weight=w)
    lr=LogisticRegression(C=.45,max_iter=1000).fit(s.transform(z),y,sample_weight=w)
    j=dict(schema='eps-v16.1-endpoint-logistic-1',features=list(FEATURES),mean=s.mean_.tolist(),scale=s.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),count=len(y),positive=int(y.sum()),scenes=len(stats),seed=arg.seed,source='Procedural synthetic lead paths. Visible true endpoints positive; neighbouring/hidden candidates negative. Not real-world calibrated.')
    out.write_text(json.dumps(j,indent=2));Path('research/v16_1/training_manifest.json').write_text(json.dumps(stats,indent=2))
    np.savez_compressed('research/v16_1/training_features.npz',X=z,y=y,weights=w,feature_names=np.array(FEATURES))
    print('trained',len(y),'candidates, positives',y.sum(),'scenes',len(stats),flush=True)
if __name__=='__main__':main()
