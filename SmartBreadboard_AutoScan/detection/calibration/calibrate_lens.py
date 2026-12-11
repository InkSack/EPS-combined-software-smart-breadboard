"""Calibrate your camera from printed chessboard photographs (OpenCV, local only).
The camera and its focus/resolution settings must stay fixed after calibration.
A separate check folder provides independent reprojection diagnostics.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
def main():
    try: import cv2
    except ImportError: raise SystemExit('OpenCV is required; use the existing V6 Python environment. No packages are downloaded by this script.')
    p=argparse.ArgumentParser();p.add_argument('fit_folder');p.add_argument('--check-folder');p.add_argument('--square-mm',type=float,default=20);p.add_argument('--cols',type=int,default=7);p.add_argument('--rows',type=int,default=5);p.add_argument('--output',default='lens_calibration.json');a=p.parse_args()
    if a.square_mm<=0 or min(a.cols,a.rows)<3:raise SystemExit('Invalid target dimensions.')
    object_points=np.zeros((a.rows*a.cols,3),np.float32);object_points[:,:2]=np.mgrid[0:a.cols,0:a.rows].T.reshape(-1,2)*a.square_mm
    size=None; rejected=[]
    def read_folder(folder):
        nonlocal size
        out=[]
        if not folder:return out
        for f in sorted(Path(folder).iterdir()):
            if f.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'):continue
            # Image orientations must match camera's unrotated output.
            im=cv2.imread(str(f),cv2.IMREAD_GRAYSCALE)
            if im is None:rejected.append([f.name,'unreadable']);continue
            wh=im.shape[::-1]
            if size is None:size=wh
            if size!=wh:rejected.append([f.name,'size mismatch']);continue
            ok,pts=cv2.findChessboardCornersSB(im,(a.cols,a.rows),flags=cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY)
            if not ok:rejected.append([f.name,'checkerboard not found']);continue
            out.append((f.name,pts.astype(np.float32)))
        return out
    train=read_folder(a.fit_folder)
    if len(train)<10:raise SystemExit(f'Only {len(train)} usable fit photos; need >=10, preferably 12–15 diverse views. Rejected: {rejected}')
    checks=read_folder(a.check_folder)
    rms,K,D,rv,tv=cv2.calibrateCamera([object_points.copy() for _ in train],[x[1] for x in train],size,None,None)
    def reproj(name,obs,r,t):
        pred=cv2.projectPoints(object_points,r,t,K,D)[0]
        e=np.linalg.norm((obs-pred).reshape(-1,2),axis=1)
        return {'image':name,'rmse_px':float(np.sqrt(np.mean(e**2))),'max_px':float(e.max())}
    fit=[reproj(n,o,r,t) for (n,o),r,t in zip(train,rv,tv)]
    check=[]
    for n,o in checks:
        ok,r,t=cv2.solvePnP(object_points,o,K,D)
        if ok:check.append(reproj(n,o,r,t))
        else:rejected.append([n,'pose not solved'])
    result=dict(image_size=list(size),inner_corners=[a.cols,a.rows],square_mm=a.square_mm,camera_matrix=K.tolist(),distortion=D.ravel().tolist(),overall_fit_rms_px=float(rms),fit_views=fit,check_views=check,rejected=rejected,warning='Check views solve pose using their corners but do not refit lens intrinsics. Low reprojection error is insufficient on its own: verify with independent board landmarks and inspect edges; no actual camera results are bundled.')
    Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
