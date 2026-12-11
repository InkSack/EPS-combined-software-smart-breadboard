"""Transformation-equivariance checks on existing actual photos, not new independent photographs."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from board_registration import *
from research.v15.benchmark import error
base=Path(__file__).resolve().parent
cases=[('03',17),('04',30),('05',30),('08',63),('10',30),('12',30),('14',30),('18',30)]
results=[]
for name,n in cases:
    im=Image.open(base.parent/'v11_photos'/f'board_{name}.jpg').convert('RGB');p=Profile(n);basefit=register(im,p)
    if not basefit.valid:continue
    w,h=im.size;src=np.array(im)
    M=np.array([[0,-1,h-1],[1,0,0],[0,0,1.]])
    variants=[('rotate_90',cv2.warpPerspective(src,M,(h,w)),M)]
    M=np.diag([.72,.72,1.]);a=cv2.warpPerspective(src,M,(round(w*.72),round(h*.72)));variants.append(('downscale_lowlight',np.clip(a.astype(float)*.78,0,255).astype('uint8'),M))
    q=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]);q2=np.float32([[w*.06,h*.08],[w*.97,h*.03],[w*.94,h*.93],[w*.03,h*.97]]);M=cv2.getPerspectiveTransform(q,q2);variants.append(('perspective',cv2.warpPerspective(src,M,(w,h),borderValue=(100,100,100)),M))
    for mode,a,M in variants:
        r=register(Image.fromarray(a),p);e=error(r,M@basefit.H)
        item=dict(file=name,transform=mode,valid=r.valid,relative_error_pitch=e,success=bool(e and e[1]<.35))
        print(item,flush=True);results.append(item)
(base/'transform_replay.json').write_text(json.dumps(results,indent=2))
