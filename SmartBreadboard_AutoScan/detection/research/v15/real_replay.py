"""Existing attributed actual photographs: visual registration development replay."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from board_registration import *
from board_map import build
base=Path(__file__).resolve().parent
a=json.loads((base/'real_landmarks.json').read_text())['photos']
for name,n in [('board_00.jpg',63),('board_11.jpg',63),('board_15.jpg',63),('board_16.jpg',20)]:
    a.append(dict(file=name,columns=n,unverified_profile=True))
for name,n in [('bits_dali.jpg',63),('lm358_board.jpg',63),('eeg.jpg',63),('water_level.jpg',30),('etekcity.jpg',17)]:
    a.append(dict(file=name,columns=n,other_source=True,unverified_profile=True))
results=[]
for info in a:
    source=base.parent/('board_photos' if info.get('other_source') else 'v11_photos')/info['file']
    im=Image.open(source).convert('RGB');p=Profile(info['columns']);t=time.time();r=register(im,p)
    result=dict(info,valid=r.valid,seconds=round(time.time()-t,2),quality=r.quality)
    if r.valid:
        pix=project(r.H,p.points);local_pitch=float(np.median(np.linalg.norm(np.diff(pix.reshape(10,p.columns,2),axis=1),axis=2)))
        for key,model in [('corners',p.corners),('sites',p.points)]:
            if key in info:
                errors=cKDTree(project(r.H,model)).query(np.array(info[key]))[0]/local_pitch
                result['landmark_error_pitch']=errors.tolist();result['landmark_median_pitch']=float(np.median(errors));result['landmark_max_pitch']=float(errors.max())
        result['rail_rows']=len(r.export()['rails'])
    print(info['file'],r.valid,'landmarks',result.get('landmark_error_pitch'),'rails',result.get('rail_rows'),flush=True)
    results.append(result)
    out=overlay(im,r);out.thumbnail((900,700));out.save(base/('overlay_'+info['file']))
(base/'real_replay.json').write_text(json.dumps(results,indent=2))
