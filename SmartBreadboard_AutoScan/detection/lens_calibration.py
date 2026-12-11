"""Optional OpenCV lens calibration CLI. Use physical checkerboard, same camera resolution/optics."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image

def correct(im,cal):
    if cal.get('schema')!='eps-v15-lens-1' or list(im.size)!=cal.get('image_size'):raise ValueError('Lens calibration must match this exact oriented image resolution.')
    k=np.asarray(cal['camera_matrix'],float);d=np.asarray(cal['distortion'],float)
    if k.shape!=(3,3) or not np.isfinite(k).all() or not np.isfinite(d).all():raise ValueError('Invalid camera calibration parameters.')
    return Image.fromarray(cv2.undistort(np.asarray(im.convert('RGB')),k,d))

def calibrate(paths,cols,rows,square):
    obj=np.zeros((cols*rows,3),np.float32);obj[:,:2]=np.mgrid[0:cols,0:rows].T.reshape(-1,2)*square
    oo=[];ii=[];size=None
    for path in paths:
        im=np.asarray(Image.open(path).convert('RGB'));g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        if size and size!=(g.shape[1],g.shape[0]):raise ValueError('All images must have identical resolution/orientation.')
        size=(g.shape[1],g.shape[0]);ok,pts=cv2.findChessboardCornersSB(g,(cols,rows))
        if ok:oo.append(obj.copy());ii.append(pts)
    if len(ii)<10:raise ValueError('Need at least ten successful, distinctly angled checkerboard photos.')
    rms,k,d,_,_=cv2.calibrateCamera(oo,ii,size,None,None)
    if not np.isfinite(rms) or rms>1.5:raise ValueError(f'Reprojection RMS {rms:.2f} px too high; recapture varied angles.')
    return {'schema':'eps-v15-lens-1','image_size':list(size),'camera_matrix':k.tolist(),'distortion':d.tolist(),'rms_pixels':float(rms),'accepted_images':len(ii),'warning':'Exact oriented resolution and unchanged lens geometry; revalidate after AF/camera changes.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--cols',type=int,default=9);p.add_argument('--rows',type=int,default=6);p.add_argument('--square-mm',type=float,default=20);p.add_argument('--out',default='lens.json');a=p.parse_args()
    files=[f for f in Path(a.folder).iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png')];cal=calibrate(files,a.cols,a.rows,a.square_mm);Path(a.out).write_text(json.dumps(cal,indent=2));print('Saved',a.out,'RMS',cal['rms_pixels'])
