from pathlib import Path
import cv2,numpy as np,json,re
classes=['background','no-damage','minor-damage','major-damage','destroyed']
cv2.setNumThreads(1)
def load(key,split='train'):
    root=Path('citdata')/split
    label=json.loads((root/'labels'/(key+'.json')).read_text())
    mask=np.zeros((1024,1024),np.uint8)
    for item in label['features']['xy']:
        pts=np.array(re.findall(r'(-?[\d.]+)\s+(-?[\d.]+)',item['wkt']),dtype=float).round().astype('int32')
        value=item['properties'].get('subtype')
        if len(pts)>=3:cv2.fillPoly(mask,[pts],classes.index(value) if value in classes else 255)
    a,b=[cv2.imread(str(root/'images'/(key+'_'+t+'.jpg'))) for t in ['pre','post']]
    assert a.shape==b.shape==(1024,1024,3)
    return a,b,mask
def keys(split):
    root=Path('citdata')/split
    return sorted(f.stem for f in (root/'labels').glob('*.json') if all((root/'images'/(f.stem+'_'+t+'.jpg')).exists() for t in ('pre','post')))
