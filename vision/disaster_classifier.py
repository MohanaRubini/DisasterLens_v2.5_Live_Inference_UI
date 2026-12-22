"""Pair-only disaster type classifier. Trained exclusively on CIT's 400 train pairs."""
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import joblib

MODEL=Path(__file__).with_name('disaster_type.joblib')
def features(a,b):
    # Use image content only. Never use filenames, event IDs or annotations
    # as inference features. Preserve paired context and coarse spatial variation.
    def channels(im):
        im=cv2.resize(im,(192,192),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
        lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        dx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)
        dy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
        mag=np.sqrt(dx*dx+dy*dy)
        return im.astype('float32'),hsv,lab,g,mag
    x,h1,l1,g1,e1=channels(a)
    y,h2,l2,g2,e2=channels(b)
    delta=np.abs(x-y)
    gray_diff=np.abs(g1.astype('float32')-g2)
    lab_diff=np.abs(l1.astype('float32')-l2)
    out=[]
    def hist(z,n,upper):
        cnt=np.histogram(z,bins=n,range=(0,upper))[0].astype('float32')
        return cnt/max(1,cnt.sum())
    def stats(z):
        return [z.mean(),z.std(),*np.percentile(z,[10,25,50,75,90])]
    for rgb,h,l,g,e in ((x,h1,l1,g1,e1),(y,h2,l2,g2,e2)):
        for v,n,u in [(h[:,:,0],18,180),(h[:,:,1],12,256),(h[:,:,2],12,256),(l[:,:,1],12,256),(l[:,:,2],12,256),(g,16,256),(np.minimum(e,511),12,512)]:
            out.extend(hist(v,n,u));out.extend(stats(v))
        hh=h[:,:,0];ss=h[:,:,1];vv=h[:,:,2]
        # Common water/vegetation/soil/dark-area proxies, not hard event rules.
        for mask in [(hh>=35)&(hh<=90)&(ss>50),(hh>=90)&(hh<=135)&(ss>30),(hh<28)&(ss>35),(ss<35)&(vv>120),(vv<55),(e<20)]:
            out.append(mask.mean())
    for z in [delta[:,:,0],delta[:,:,1],delta[:,:,2],gray_diff,lab_diff[:,:,1],lab_diff[:,:,2],np.abs(e2-e1),np.minimum(e1,e2)]:
        out.extend(hist(np.minimum(z,255),16,256));out.extend(stats(z))
    # Summarise statistics over a 4x4 grid in a permutation-tolerant way.
    grid=[]
    for i in range(0,192,48):
        for j in range(0,192,48):
            r=np.s_[i:i+48,j:j+48]
            row=[]
            for z in [h1[:,:,1],h2[:,:,1],h1[:,:,2],h2[:,:,2],l1[:,:,1],l2[:,:,1],l1[:,:,2],l2[:,:,2],e1,e2,gray_diff]:
                v=z[r];row.extend([v.mean(),v.std()])
            grid.append(row)
    grid=np.asarray(grid)
    out.extend(np.concatenate([grid.mean(0),grid.std(0),np.percentile(grid,[10,50,90],axis=0).ravel()]))
    return np.asarray(out,dtype='float32')

@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL)

def classify(a,b):
    m=load_model()
    v=features(a,b)[None]
    prob=m.predict_proba(v)[0]
    order=np.argsort(prob)[::-1]
    top,second=order[:2]
    # The scores are model probability estimates, not calibrated certainty.
    score=float(prob[top]);margin=float(prob[top]-prob[second])
    label=str(m.classes_[top])
    confidence='medium' if score>=0.55 and margin>=0.15 else 'low'
    return {'disaster_type':label,'disaster_type_confidence':confidence,
      'disaster_type_score':round(score,4),'disaster_source':'local_cit_classifier',
      'disaster_alternatives':[{'label':str(m.classes_[i]),'score':round(float(prob[i]),4)} for i in order[:3]],
      'disaster_evidence':'CIT-trained paired-image classifier prediction; scores are uncalibrated. Review the satellite imagery.'}
