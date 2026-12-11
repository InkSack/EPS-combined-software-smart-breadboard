"""Offline planar calibration with independent check points. Requires NumPy and Pillow.
Points must be located on the board plane, not raised component bodies.
The input photo should already be lens-undistorted if lens calibration is used.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
def normalize(p):
    center=p.mean(axis=0);d=np.linalg.norm(p-center,axis=1).mean()
    if d<=1e-10:raise ValueError('Degenerate point set.')
    s=2**.5/d;T=np.array([[s,0,-s*center[0]],[0,s,-s*center[1]],[0,0,1]])
    return transform(T,p),T
def transform(H,p):
    p=np.asarray(p,dtype=float)
    q=np.column_stack([p,np.ones(len(p))])@H.T
    if np.any(np.abs(q[:,2])<1e-10):raise ValueError('Mapping approaches infinity.')
    return q[:,:2]/q[:,2,None]
def fit(src,dst):
    src=np.asarray(src,dtype=float);dst=np.asarray(dst,dtype=float)
    if len(src)<4 or src.shape!=dst.shape or src.shape[1:]!=(2,) or not np.all(np.isfinite([src,dst])):raise ValueError('At least four finite 2D correspondences required.')
    s,ts=normalize(src);d,td=normalize(dst);A=[]
    for (x,y),(u,v) in zip(s,d):
        A.extend([[-x,-y,-1,0,0,0,u*x,u*y,u],[0,0,0,-x,-y,-1,v*x,v*y,v]])
    A=np.array(A)
    if np.linalg.matrix_rank(A)<8:raise ValueError('Points are degenerate; spread them across both axes.')
    _,_,v=np.linalg.svd(A,full_matrices=True)
    H=np.linalg.inv(td)@v[-1].reshape(3,3)@ts
    if abs(H[2,2])<1e-12:raise ValueError('Invalid homography.')
    return H/H[2,2]
def error(H,source,target):
    e=np.linalg.norm(transform(H,source)-np.asarray(target),axis=1)
    return {'rmse_mm':float(np.sqrt(np.mean(e**2))),'max_mm':float(max(e)),'per_point_mm':e.tolist(),'points':len(e)}
def load_points(a):
    arr=np.asarray(a,dtype=float)
    if arr.ndim!=2 or arr.shape[1]!=4:raise ValueError('Each point is [image_x,image_y,board_x_mm,board_y_mm].')
    return arr[:,:2],arr[:,2:]
def main():
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('points_json');p.add_argument('--output',default='board_rectified.png');p.add_argument('--report',default='board_calibration.json');p.add_argument('--pixels-per-mm',type=float,default=12)
    a=p.parse_args();cfg=json.loads(Path(a.points_json).read_text());s,d=load_points(cfg['fit_points']);H=fit(s,d)
    width=float(cfg['width_mm']);height=float(cfg['height_mm']);scale=a.pixels_per_mm
    if not (0<width<=500 and 0<height<=500 and 0<scale<=30):raise ValueError('Invalid board size or scale.')
    # Inverse map from rectified pixel coords to original image coords.
    S=np.diag([scale,scale,1]);inv=np.linalg.inv(S@H);inv/=inv[2,2]
    im=ImageOps.exif_transpose(Image.open(a.image)).convert('RGB')
    output=im.transform((round(width*scale),round(height*scale)),Image.Transform.PERSPECTIVE,tuple(inv.ravel()[:8]),Image.Resampling.BICUBIC)
    output.save(a.output)
    report={'input':str(Path(a.image).name),'input_dimensions':im.size,'image_to_board_mm':H.tolist(),'fit':error(H,s,d),'independent_check':None,'pixels_per_mm':scale,'board_dimensions_mm':[width,height],'warning':'Only valid on the board plane. Raised components can shift due to parallax. Four-point fit error alone does not demonstrate accuracy.'}
    if cfg.get('check_points'):
        x,y=load_points(cfg['check_points']);report['independent_check']=error(H,x,y)
        report['within_proposed_goal']=report['independent_check']['max_mm']<=.635
    Path(a.report).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
