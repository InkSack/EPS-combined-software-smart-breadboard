"""Replay two development photographs and independent source holdouts."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from PIL import Image,ImageDraw
from scene_rank_v162 import SceneRanker
from registered_scan import register_board,RegisteredBoard
from scene import overlap
m=SceneRanker();base=ROOT/'research/v16_2';p=ROOT/'research/v11_photos'
man={r['file']:r for r in json.load(open(p/'manifest.json'))};report=[]
for f,source in [('phone_development.jpeg','development'),('board_03.jpg','development'),('board_18.jpg','previous holdout'),('board_04.jpg','development empty'),('board_08.jpg','development empty'),('board_16.jpg','previous holdout empty')]:
 path=base/f if f.startswith('phone') else p/f;im=Image.open(path).convert('RGB');t=time.monotonic();b=register_board(im)
 if not isinstance(b,RegisteredBoard):
  report.append(dict(file=f,source=source,registered=False));print(f,'no reliable auto-registration; fallback',flush=True);continue
 ds,info=m.scan(im,b.reg);ann=json.load(open(base/'phone_development.json')) if f.startswith('phone') else [] if 'empty' in source else man[f]['annotations']
 out=b.overlay(im);d=ImageDraw.Draw(out)
 det=[]
 for i,x in enumerate(ds):
  d.rectangle(x.box,outline='#05df94' if x.prediction.label else '#ffbb40',width=2)
  d.text((x.box[0]+1,x.box[1]),str(i+1),fill='white',stroke_width=1,stroke_fill='black')
  det.append(dict(box=x.box,label=x.prediction.label,candidate=x.prediction.candidate,score=x.prediction.score))
 hit=[]
 for cl,bb in ann:
  best=max(ds,key=lambda x:overlap(x.box,bb)[0],default=None)
  if best and overlap(best.box,bb)[0]>=.30:hit.append(dict(label=cl,detected=best.prediction.label,match=best.prediction.label==cl,iou=overlap(best.box,bb)[0]))
 rails=b.reg.export()['rails']
 a=dict(file=f,source=source,registered=True,columns=b.reg.profile.columns,terminal_candidates=len(b.holes),fit_residual=b.reg.quality['median_error_pitch'],rail_rows=len(rails),rail_candidates=sum(h['status']=='aperture_candidate' for r in rails for h in r['holes']),proposals=info['proposals'],detections=det,body_annotations=len(ann),hits=hit,seconds=round(time.monotonic()-t,2))
 report.append(a);print(f,a['columns'],'det',len(ds),'hits',len(hit),'correct',sum(q['match'] for q in hit),'seconds',a['seconds'],[(q['label'],q['candidate']) for q in det],flush=True)
 out.save(base/(path.stem+'_result.jpg'))
json.dump(report,open(base/'replay.json','w'),indent=2)
