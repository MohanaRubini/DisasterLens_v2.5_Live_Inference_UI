from data import *
def examples(a,b,polys):
    result=[]
    for p in polys:
        x,y,w,h=cv2.boundingRect(p)
        side=max(32,int(1.5*max(w,h)))
        x=x+(w-side)//2;y=y+(h-side)//2
        x1=max(x,0);y1=max(y,0)
        def resize(im):
            cut=im[y1:y+side,x1:x+side]
            pad=cv2.copyMakeBorder(cut,y1-y,max(0,y+side-im.shape[0]),x1-x,max(0,x+side-im.shape[1]),cv2.BORDER_REFLECT)
            return cv2.resize(pad,(40,40),interpolation=cv2.INTER_AREA if side>40 else cv2.INTER_LINEAR)
        mask=np.zeros((40,40),np.uint8)
        cv2.fillPoly(mask,[np.rint((p-[x,y])*40/side).astype('int32')],255)
        result.append(np.dstack((resize(a),resize(b),mask)))
    return np.asarray(result)
def labeled(k):
    rows=json.loads(Path('citdata/train/labels/'+k+'.json').read_text())['features']['xy']
    polys=[];labels=[]
    for item in rows:
        pts=np.array(re.findall(r'(-?[\d.]+)\s+(-?[\d.]+)',item['wkt']),dtype=float).round().clip(0,1023).astype('int32')
        value=item['properties'].get('subtype')
        if len(pts)>=3 and value in classes[1:]:
            polys.append(pts);labels.append(classes.index(value)-1)
    return polys,labels
if __name__=='__main__':
    parts=[];ys=[];groups=[]
    for idx,k in enumerate(keys('train')):
        a,b,m=load(k)
        polys,labels=labeled(k)
        if labels:parts.append(examples(a,b,polys));ys.extend(labels);groups.extend([idx]*len(labels))
    np.save('patches.npy',np.vstack(parts))
    old=np.load('embeddings.npz')
    assert np.array_equal(ys,old['y']) and np.array_equal(groups,old['g'])
    print('verified',len(ys))
