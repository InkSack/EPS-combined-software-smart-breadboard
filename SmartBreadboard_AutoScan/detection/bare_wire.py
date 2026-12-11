"""Find exposed straight jumpers on a dark registered terminal strip."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def wire_regions(image, board, boxes):
    from board_registration import project
    from detector import Detection, Prediction

    reg = board.reg
    points = project(reg.H, reg.profile.points)
    tree = cKDTree(points)
    pitch = float(np.median(tree.query(points, k=2)[0][:, 1]))
    if pitch < 10:
        return []
    grey = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    # Bright, thin lead on dark plastic. Exclude white boards, lettering
    # outside the hole grid, and leads belonging to detected packages.
    hull = np.zeros_like(grey)
    cv2.fillConvexPoly(hull, cv2.convexHull(points.astype(np.int32)), 255)
    hull = cv2.dilate(hull, np.ones((max(3, round(pitch*.6)),)*2, np.uint8))
    if np.median(grey[hull > 0]) > 95:
        return []
    for x1,y1,x2,y2 in boxes:
        margin = round(.6*pitch)
        cv2.rectangle(hull,(int(x1)-margin,int(y1)-margin),(int(x2)+margin,int(y2)+margin),0,-1)
    width = max(3, round(.35*pitch) | 1)
    ridge = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(width,width)))
    pixels = np.uint8((ridge > 32) & (grey > 125) & (hull > 0))
    kernel = max(3, round(.10*pitch) | 1)
    pixels = cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, np.ones((kernel,kernel),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels)
    regions = []
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i])
        if max(w,h) < .9*pitch or area < 12:
            continue
        yy,xx = np.nonzero(labels[y:y+h,x:x+w] == i)
        coords = np.column_stack((xx+x, yy+y))
        centre = coords.mean(axis=0)
        _,_,axes = np.linalg.svd(coords-centre, full_matrices=False)
        along,across = ((coords-centre) @ axes.T).T
        if np.ptp(across) > .35*pitch or np.ptp(along) < 5*np.ptp(across):
            continue
        tips = centre + np.array([[along.min()],[along.max()]])*axes[0]
        distances, ids = tree.query(tips)
        if ids[0] == ids[1] or max(distances) > .46*pitch:
            continue
        regions.append(Detection((x,y,x+w,y+h), Prediction("Jumper wire", "Jumper wire", "Exposed wire candidate"),
                                 tuple(tuple(map(float, tip)) for tip in tips)))
    return regions
