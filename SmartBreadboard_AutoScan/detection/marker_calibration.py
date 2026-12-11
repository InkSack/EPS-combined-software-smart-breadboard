"""Optional board-mounted tags; learn physical placement from a confirmed grid, never assume dimensions."""
import cv2,numpy as np
from board_registration import project,Profile,Registration,aperture_candidates,diagnostics,refine,corroborate
from board_map import build

IDS=(10,11,12,13)
def detect(im):
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    g=cv2.cvtColor(np.asarray(im.convert('RGB')),cv2.COLOR_RGB2GRAY)
    if hasattr(cv2.aruco,'ArucoDetector'):
        corners,ids,_=cv2.aruco.ArucoDetector(dictionary,cv2.aruco.DetectorParameters()).detectMarkers(g)
    else:corners,ids,_=cv2.aruco.detectMarkers(g,dictionary)
    return {int(i):np.asarray(c).reshape(4,2) for c,i in zip(corners,ids.ravel()) if int(i) in IDS} if ids is not None else {}

def learn(im,r):
    if not r.valid or not r.confirmed:raise ValueError('First verify the numbered terminal grid.')
    tags=detect(im)
    if len(tags)<3:raise ValueError('Attach at least 3 of the 4 printed tags on the same plane as the hole entrances, then capture again.')
    return {'schema':'eps-v15-marker-1','columns':r.profile.columns,'gap':r.profile.gap,'markers':{str(i):project(np.linalg.inv(r.H),c).tolist() for i,c in tags.items()},'warning':'Tags must remain rigidly fixed to this specific board and coplanar with hole entrances. Verify alignment after any movement of tags or lens changes.'}

def register_markers(im,p,cal):
    if cal.get('schema')!='eps-v15-marker-1' or cal.get('columns')!=p.columns or cal.get('gap')!=p.gap:raise ValueError('Marker calibration does not match the selected board profile.')
    tags=detect(im);common=sorted(set(tags)&set(map(int,cal['markers'])))
    if len(common)<3:raise ValueError('At least 3 previously calibrated tags must be visible.')
    uv=np.vstack([cal['markers'][str(i)] for i in common]);xy=np.vstack([tags[i] for i in common])
    if np.linalg.matrix_rank(uv-uv.mean(0))<2 or np.ptp(uv[:,0])<.6*(p.columns-1) or np.ptp(uv[:,1])<.7*p.rows[-1]:raise ValueError('Tags must span both board axes.')
    H,mask=cv2.findHomography(uv,xy,cv2.RANSAC,2.5)
    if H is None or mask.sum()<len(uv)-2:raise ValueError('Marker geometry is inconsistent.')
    pts=aperture_candidates(im)[0];m=build(im)
    if len(m.holes):pts=np.vstack([pts,m.holes])
    if len(pts)<35:raise ValueError('Not enough current aperture evidence to validate marker pose.')
    q,*_=diagnostics(H,p,pts,im.size);q=corroborate(H,p,m.holes,q)
    return Registration(p,im.size,H,pts,q,bool(q['valid']),'Calibrated tags','Fixed tag pose checked against current grid. Verify physical tags have not shifted.' if q['valid'] else 'Marker pose not corroborated by current aperture evidence.')

def save_sheet(path):
    from PIL import Image,ImageDraw
    dct=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    sheet=Image.new('RGB',(1000,1000),'white');d=ImageDraw.Draw(sheet)
    for k,i in enumerate(IDS):
        if hasattr(cv2.aruco,'generateImageMarker'):a=cv2.aruco.generateImageMarker(dct,i,240)
        else:a=cv2.aruco.drawMarker(dct,i,240)
        x=105+k%2*500;y=80+k//2*460
        sheet.paste(Image.fromarray(a).convert('RGB'),(x,y));d.text((x,y+250),f'Tag {i}  - cut with white margin',fill='black')
    d.text((30,970),'Fix tags at different corners on the same plane as hole openings; recalibrate after moving tags.',fill='black')
    sheet.save(path)
