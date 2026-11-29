"""Exploratory 2-D feature matching; does not certify metric camera alignment."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REAL=Path('/mnt/project/datasets/nuscenes-v1.0-trainval/sweeps/CAM_FRONT/n008-2018-08-01-15-52-19-0400__CAM_FRONT__1533153558512404.jpg')
HUG=ROOT/'operations/hugsim_native_renderer_smoke_20261125/results/native_CAM_FRONT.png'
STREET=ROOT/'operations/streetworld_0071_hug_anchor_20261126/results/A.png'
OUT=ROOT/'operations/streetworld_0071_hug_anchor_20261126/results/STATIC_FEATURE_DIAGNOSTIC.json'


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def features(image,mask):
    detector=cv2.SIFT_create(nfeatures=3000)
    return detector.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),mask)


def main():
    reference=cv2.imread(str(REAL));assert reference is not None and reference.shape[:2]==(900,1600)
    reference=cv2.resize(reference,(800,450),interpolation=cv2.INTER_AREA)
    mask=np.zeros((450,800),np.uint8);mask[0:260,0:340]=255  # static-building ROI; conservative, not segmentation GT
    key0,des0=features(reference,mask);records={}
    for name,path in [('hugsim',HUG),('streetworld',STREET)]:
        image=cv2.imread(str(path));assert image is not None and image.shape==reference.shape
        key,des=features(image,mask)
        knn=cv2.BFMatcher(cv2.NORM_L2).knnMatch(des0,des,k=2) if des0 is not None and des is not None and len(des)>=2 else []
        matches=[pair[0] for pair in knn if len(pair)==2 and pair[0].distance < .75*pair[1].distance]
        rec={'sha256':digest(path),'reference_keypoints':len(key0),'render_keypoints':len(key),'ratio_matches':len(matches),'homography_inliers':None,'homography_median_reprojection_error_px':None}
        if len(matches)>=4:
            a=np.float32([key0[m.queryIdx].pt for m in matches]);b=np.float32([key[m.trainIdx].pt for m in matches])
            H,inlier=cv2.findHomography(a,b,cv2.RANSAC,3.0)
            if H is not None and inlier is not None and int(inlier.sum())>=4:
                predicted=cv2.perspectiveTransform(a[:,None,:],H)[:,0,:];err=np.linalg.norm(predicted-b,axis=1);sel=inlier.ravel().astype(bool)
                rec.update(homography_inliers=int(sel.sum()),homography_median_reprojection_error_px=float(np.median(err[sel])),homography=H.tolist())
        records[name]=rec
    out={'status':'exploratory_feature_diagnostic','reference_sha256':digest(REAL),'mask_roi_pixels':[0,0,340,260],
         'records':records,'accepted_for_training':False,
         'scope':'Exploratory 2-D SIFT matches/homography within one image ROI; image time/pose and reconstruction differ. No 3-D, metric calibration, fidelity ranking, or independent statistical test.'}
    OUT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
