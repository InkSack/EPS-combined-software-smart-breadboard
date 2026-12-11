"""One common coordinate model for detector, display and pin workbench."""
import numpy as np
from PIL import ImageDraw
from board_map import build
from board_registration import suggest_profile,project

class RegisteredBoard:
    def __init__(self,reg):
        self.reg=reg;self.size=reg.size;self.valid=reg.valid;self.data=reg.export()
        observed=[h for h in self.data['holes'] if h['status']=='aperture_candidate']
        self.holes=np.array([h['candidate_xy'] for h in observed]);self.rails=self.data['rails'];self.gaps=[];self.recovered=0
        xy=project(reg.H,reg.profile.points).reshape(10,reg.profile.columns,2)
        self.pitch=float(np.median(np.linalg.norm(np.diff(xy,axis=1),axis=2)))
        self.reference=f'{reg.profile.columns} columns • {len(observed)}/{len(self.data["holes"])} candidate-supported • numbering provisional'
    def export(self):return self.reg.export()
    def overlay(self,im):
        im=im.copy().convert('RGB');d=ImageDraw.Draw(im);r=max(1,self.pitch*.13);w=max(1,round(self.pitch*.055))
        for h in self.data['holes']:
            if h['status']!='aperture_candidate':continue
            x,y=h['candidate_xy'];d.ellipse((x-r,y-r,x+r,y+r),outline='#00bfaa',width=w)
        for rail in self.rails:
            for h in rail['holes']:
                if h['status']!='aperture_candidate':continue
                x,y=h['image_xy'];d.rectangle((x-r,y-r,x+r,y+r),outline='#618df0',width=w)
        return im

def register_board(im,progress=None):
    if progress:progress('Locating independent apertures',.035)
    base=build(im)
    if progress:progress('Testing supported 17, 30 and 63-column layouts',.10)
    reg=suggest_profile(im,base.holes)
    return RegisteredBoard(reg) if reg.valid else base

def scan(im,model,roi=None,floor=.55,progress=None,mem=None):
    board=register_board(im,progress)
    if not isinstance(board,RegisteredBoard):
        return None,board
    if progress:progress('Separating repeated board texture, shadows and component bodies',.48)
    ds,info=model.scan(im,board.reg,floor,roi)
    if roi is None:
        from bare_wire import wire_regions
        ds=list(ds)+wire_regions(im,board,[d.box for d in ds])
    if mem:
        from detector import Detection,Prediction
        from memory import IGNORE
        found=[]
        for d in ds:
            h=mem.match(im.crop(d.box))
            if not h:found.append(d)
            elif h[0]!=IGNORE:found.append(Detection(d.box,Prediction(h[0],h[0],'Remembered tag',None,0,0,h[1])))
        ds=found
    info.update(_geometry=board,_overlay=board.overlay(im),pitch=board.pitch,reason=f'Registered board scan: {len(ds)} component regions • {info["structural_rejected"]} structural / duplicate proposals removed • labels are visual matches')
    if progress:progress('Finished shared-grid and component verification',1.)
    return (ds,info),board
