from data import *
from network import *
from features import features
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
import joblib
def extract():
    torch.set_num_threads(4)
    net=UNet()
    net.load_state_dict(torch.load('vision/unet.pt',weights_only=True,map_location='cpu'))
    net.eval()
    xx=[];yy=[];gg=[]
    for index,k in enumerate(keys('train')):
        a,b,_=load(k)
        rows=json.loads(Path('citdata/train/labels/'+k+'.json').read_text())['features']['xy']
        polys=[];labels=[]
        for item in rows:
            pts=np.array(re.findall(r'(-?[\d.]+)\s+(-?[\d.]+)',item['wkt']),dtype=float).round().clip(0,1023).astype('int32')
            value=item['properties'].get('subtype')
            if len(pts)>=3 and value in classes[1:]:
                polys.append(pts);labels.append(classes.index(value)-1)
        if polys:
            xx.append(features(net,a,b,polys));yy.extend(labels);gg.extend([index]*len(labels))
        if index%25==0:print(index,len(yy),flush=True)
    np.savez('embeddings.npz',X=np.vstack(xx),y=yy,g=gg)
if __name__=='__main__':extract()
