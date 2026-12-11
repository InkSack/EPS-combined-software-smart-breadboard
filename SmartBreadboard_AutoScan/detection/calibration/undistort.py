"""Apply a saved OpenCV lens calibration locally. No networking."""
import argparse,json
from pathlib import Path
import numpy as np
def main():
    try:import cv2
    except ImportError:raise SystemExit('Use an existing environment with OpenCV installed.')
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('calibration');p.add_argument('output');a=p.parse_args()
    c=json.loads(Path(a.calibration).read_text());im=cv2.imread(a.image)
    if im is None:raise SystemExit('Cannot read image.')
    if list(im.shape[:2][::-1])!=c['image_size']:raise SystemExit('Resolution mismatch. Recalibrate at this camera setting; do not silently scale.')
    K=np.array(c['camera_matrix']);D=np.array(c['distortion'])
    out=cv2.undistort(im,K,D);assert cv2.imwrite(a.output,out),'Cannot write output image'
if __name__=='__main__':main()
