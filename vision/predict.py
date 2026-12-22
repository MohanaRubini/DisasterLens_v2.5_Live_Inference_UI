from network import *
from pathlib import Path
import numpy as np,cv2,os,io,hashlib,json
from PIL import Image
from transformers import Mask2FormerForUniversalSegmentation,Mask2FormerImageProcessor
from functools import lru_cache
from scipy.ndimage import maximum_filter,label
from skimage.segmentation import watershed
torch.set_num_threads(3)
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
@lru_cache
def segmenter():
    path=root.parent/'m2'
    path=str(path) if (path/'model.safetensors').exists() else 'Firework2026/mask2former-satellite'
    opts={'revision':'05b2be46549b92bddf6e94081aed14e9be0244b8'}
    return Mask2FormerForUniversalSegmentation.from_pretrained(path,**opts).eval(),Mask2FormerImageProcessor.from_pretrained(path,**opts)
@lru_cache
def damage_model():
    net=UNet()
    net.load_state_dict(torch.load(root/'unet.pt',map_location='cpu',weights_only=True))
    return net.eval()
@torch.inference_mode()
def buildingmap(a):
    net,proc=segmenter()
    h,w=a.shape[:2]
    out=net(**proc(a[:,:,::-1].copy(),return_tensors='pt'))
    masks=torch.nn.functional.interpolate(out.masks_queries_logits,size=(384,384),mode='bilinear',align_corners=False).sigmoid()
    sem=torch.einsum('bqc,bqhw->bchw',out.class_queries_logits.softmax(-1)[:,:,:-1],masks)
    return torch.nn.functional.interpolate(sem,size=(h,w),mode='bilinear',align_corners=False)[0].numpy()
def margin(m):
    return (m[7]-m[:7].max(0)).astype('float16').astype('float32')
def footprints(a):
    if a.shape[:2]!=(1024,1024):raise ValueError("Use 1024 x 1024 CIT tiles.")
    raw=margin(buildingmap(a))
    fine=np.zeros_like(raw)
    for i in [0,512]:
        for j in [0,512]:
            x=max(0,i-64);y=max(0,j-64)
            sub=a[x:i+576,y:j+576]
            fine[i:i+512,j:j+512]=margin(buildingmap(sub))[i-x:i-x+512,j-y:j-y+512]
    return polygons((.65*raw+.35*fine>0).astype('uint8'))
def polygons(mask):
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    smooth=cv2.GaussianBlur(dist,(7,7),1.6)
    peaks=label((smooth==maximum_filter(smooth,size=21))&(smooth>3))[0]
    instances=watershed(-smooth,peaks,mask=mask)
    contours=[]
    from scipy.ndimage import find_objects
    for i,sl in enumerate(find_objects(instances),1):
        if sl is None:continue
        seg=(instances[sl]==i).astype(np.uint8)
        cs=cv2.findContours(seg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        c=max(cs,key=cv2.contourArea)
        if cv2.contourArea(c)<40:continue
        p=cv2.approxPolyDP(c,1.6,True).reshape(-1,2)+[sl[1].start,sl[0].start]
        if len(p)>=3:contours.append(p.astype(np.int32))
    return contours
@lru_cache
def aggregator():
    import joblib
    return joblib.load(root/'aggregation.joblib')
@torch.inference_mode()
def predict(a,b,polys):
    from fusion import infer
    predictions=infer(damage_model(),aggregator()[0],a,b,polys) if polys else []
    buildings=[]
    for i,(p,index) in enumerate(zip(polys,predictions)):
        d=['no_damage','minor','major','destroyed','unknown'][index]
        buildings.append(dict(building_id='B'+str(i+1),polygon=p.tolist(),damage_severity=d,damage_confidence=None))
    return dict(model_version='CIT-v2',image_width=int(a.shape[1]),image_height=int(a.shape[0]),coordinate_space='original_after_image_pixels',analysis_status='complete',buildings=buildings)
def process(a,b):
    if a.shape!=b.shape or a.shape[:2]!=(1024,1024):raise ValueError('Choose matching 1024 × 1024 satellite tiles.')
    orb=cv2.ORB_create(nfeatures=3000)
    ka,da=orb.detectAndCompute(a,None)
    kb,db=orb.detectAndCompute(b,None)
    err='Unable to verify registration. Use an aligned before and after pair.'
    if da is None or db is None:raise ValueError(err)
    matches=[x[0] for x in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2) if len(x)==2 and x[0].distance<.78*x[1].distance]
    if len(matches)<8:raise ValueError(err)
    src=np.float32([ka[m.queryIdx].pt for m in matches])
    dst=np.float32([kb[m.trainIdx].pt for m in matches])
    mat,ok=cv2.estimateAffinePartial2D(src,dst)
    if mat is None or ok.sum()<8 or np.linalg.norm(mat[:,:2]-np.eye(2))>.025 or np.linalg.norm(mat[:,2])>10:raise ValueError(err)
    aa=cv2.warpAffine(a,mat,(1024,1024),borderMode=cv2.BORDER_REFLECT)
    return predict(aa,b,footprints(aa))
def practice():
    from data import keys

    cache={}
    for k in keys('practice'):
        a=cv2.imread('citdata/practice/images/'+k+'_pre.jpg')
        cache[k]=footprints(a)
        print(k,len(cache[k]),flush=True)
    cache_path=Path('footprints.json')
    cache_path.write_text(json.dumps({k:[p.tolist() for p in ps] for k,ps in cache.items()}))
if __name__=='__main__':practice()
