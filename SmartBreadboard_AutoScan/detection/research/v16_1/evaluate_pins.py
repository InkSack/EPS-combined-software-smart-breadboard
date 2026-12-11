"""Reproducible V16 vs V16.1 evaluation on distinct synthetic seeds or photos."""
import sys,json,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from PIL import Image
import numpy as np
from pin_mapping import PinMapper,Region,overlay,export_map
from pin_mapping_v16_reference import PinMapper as Old
from research.v16.pin_benchmark import scene as legacy
from realistic_scenes import scene
from board_registration import register,Profile
BASE=Path(__file__).resolve().parent

def evaluate(m,im,reg,regions,truth):
    t=time.time();mapper=m(im,reg,regions);r=mapper.run();elapsed=time.time()-t
    rows=[]
    for k,e in enumerate(r):
        ids=truth[k];pred=e['proposed_sites'];rows.append(dict(id=e['id'],label=e['label'],status=e['status'],expected=ids,predicted=pred,correct=set(ids)==set(pred),pin_matches=len(set(ids)&set(pred)),strong=e['status']=='Strong proposal',rank_score=e.get('rank_score'),rank_margin=e.get('rank_margin'),reason=e['reason'],seconds=round(elapsed/len(r),3)))
    return rows,mapper,r

def synthetic(args):
    out=[];kinds=['axial','radial','triple','dip'];stresses=['normal','bent','clutter','loose','registration','lowcontrast','one_missing','hidden']
    for i in range(args.count):
        s=args.seed+i;k=kinds[i%4];stress=stresses[(i//4)%8]
        if args.legacy:
            stress=['normal','normal','bent','hidden','one_missing','complex','loose','normal'][i//4%8]
            im,reg,r,t=legacy(s,k,stress)
        else:im,reg,r,t,_=scene(s,k,stress)
        old,_,_=evaluate(Old,im,reg,r,t)
        new,_,_=evaluate(PinMapper,im,reg,r,t)
        a=dict(seed=s,kind=k,stress=stress,old=old[0],new=new[0]);out.append(a)
        print(s,k,stress,'old',old[0]['status'],old[0]['correct'],'new',new[0]['status'],new[0]['correct'],new[0]['predicted'],flush=True)
    Path(args.out).write_text(json.dumps(out,indent=2))

def photos(args):
    out=[]
    for ph in json.loads((BASE/'real_endpoint_annotations.json').read_text())['photos']:
        file=Path(ph['file']);im=Image.open(file);reg=register(im,Profile(ph['columns']));rec={'file':str(file),'valid_grid':reg.valid}
        if not reg.valid:out.append(rec);continue
        reg.confirmed=True # research convention only; not printed label assertion
        regions=[Region('C'+str(i+1),q['label'],q['box'],'Manual body annotation') for i,q in enumerate(ph['components'])]
        # Nearest registered site to independently read approximate tips.
        temp=Old(im,reg,regions);coords=np.array([s.xy for s in temp.sites]);truth=[];err=[]
        for q in ph['components']:
            distances=np.linalg.norm(coords[None,:,:]-np.array(q['tips'])[:,None,:],axis=-1)
            idx=np.argmin(distances,axis=1);truth.append([temp.sites[j].id for j in idx]);err.append((distances[np.arange(len(idx)),idx]/temp.source_pitch).tolist())
        old,_,_=evaluate(Old,im,reg,regions,truth);new,m,r=evaluate(PinMapper,im,reg,regions,truth)
        for a,b,d in zip(old,new,err):
            a['approx_tip_error_pitch']=d;b['approx_tip_error_pitch']=d
            # Ignore annotations further than half a pitch from a fitted site.
            a['tip_landmarks_usable']=b['tip_landmarks_usable']=max(d)<=.50
        rec.update(old=old,new=new)
        overlay(im,m.sites,r,show_all=True).save(BASE/('annotated_'+file.name))
        (BASE/('map_'+file.stem+'.json')).write_text(json.dumps(export_map(reg,r),indent=2))
        print(file,'old',sum(a['correct'] for a in old),'new',sum(a['correct'] for a in new),[(a['id'],a['status'],a['correct']) for a in new],flush=True)
        out.append(rec)
    Path(args.out).write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=24000);ap.add_argument('--count',type=int,default=96);ap.add_argument('--legacy',action='store_true');ap.add_argument('--photos',action='store_true');ap.add_argument('--out',required=True);args=ap.parse_args()
    (photos if args.photos else synthetic)(args)
