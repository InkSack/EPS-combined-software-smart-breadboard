"""Optional earlier-frame change evidence, used only as a weak ranking cue."""
import cv2
import numpy as np
from lead_trace import remap

class EarlierSnapshot:
    def __init__(self,mapper,reference):
        if reference.size!=mapper.image.size:
            raise ValueError('Earlier image must have the same original dimensions and orientation.')
        self.mapper=mapper;tr=mapper.tracer;s=tr.s
        prior=np.asarray(reference.convert('L'));cur=tr.gray
        prev=cv2.warpPerspective(prior,mapper.T,(cur.shape[1],cur.shape[0]),borderValue=128).astype(np.float32)
        mask=np.zeros(cur.shape,np.uint8);p=mapper.reg.profile
        corners=np.round((p.corners+mapper.pad)*s).astype(np.int32)
        cv2.fillConvexPoly(mask,corners,255)
        for m in tr.masks.values():mask[m>.5]=0
        # Both images must preserve the same physical grid. Only tiny motion is
        # permitted: a one-hole ambiguity would defeat the comparison.
        warp=np.eye(2,3,dtype=np.float32)
        try:
            cc,warp=cv2.findTransformECC(cur/255,prev/255,warp,cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,55,1e-5),mask,3)
        except cv2.error as ex:raise ValueError('Could not align earlier photo. Use the same camera position and exposure.') from ex
        shift=float(np.linalg.norm(warp[:,2]));angle=float(abs(np.arctan2(warp[1,0],warp[0,0])))
        if cc<.75 or shift>s*.40 or angle>.012:
            raise ValueError('Earlier image alignment is ambiguous. Keep camera fixed and use a fresh previous photograph.')
        aligned=cv2.warpAffine(prev,warp,(cur.shape[1],cur.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        h=mapper.holes
        changes=[]
        for q in tr.xy:
            a=h.norm(remap(cur,q+h.delta))[h.core];b=h.norm(remap(aligned,q+h.delta))[h.core]
            # Relative hole appearance, robust to small changes in overall lighting.
            d=float(np.sqrt(np.mean(np.minimum(np.abs(a-b),120)**2))/max(30.,np.std(b)*2))
            changes.append(d)
        d=np.array(changes);quiet=d[h.clean]
        if len(quiet)<12 or np.median(quiet)>.33:
            raise ValueError('Too many apparent aperture changes; check exposure, orientation or board movement.')
        med=float(np.median(quiet));mad=float(np.median(np.abs(quiet-med)))
        self.scores=np.clip((d-med-max(.04,2.5*mad))/max(.30,5*mad),0,1)
        self.info={'alignment_correlation':float(cc),'shift_pitch':shift/s,'rotation_degrees':float(np.degrees(angle)),
                   'median_change':med,'source':'User-selected earlier snapshot; no automatic electrical assertion.'}
