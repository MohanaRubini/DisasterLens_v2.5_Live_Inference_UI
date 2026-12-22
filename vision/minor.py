import numpy as np,joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
def variables(x,t):
    raw=np.column_stack([x[:,:71],t[:,:96],t[:,192:]])
    delta=raw-np.median(raw,axis=0)
    return np.column_stack([raw,delta,delta/(np.mean(abs(delta),axis=0)+.001),x[:,71:135],t[:,96:192]])
def fit(x,y,g,mode):
    ok=y<2
    fg=(y==1)
    if mode=='localized':
        ok&=np.isin(g,g[fg])
    labels=y[ok]
    net=HistGradientBoostingClassifier(max_iter=130,learning_rate=.067,max_features=.35,max_leaf_nodes=10,l2_regularization=1.5,early_stopping=False,random_state=281)
    wt=np.bincount(labels)[labels].astype(float)**(-.8)
    return net.fit(x[ok],labels,sample_weight=wt/wt.mean())
if __name__=='__main__':
    db=np.load('embeddings.npz');g=db['g'];t=np.load('tex.npy');y=db['y']
    feat=np.vstack([variables(db['X'][g==i],t[g==i]) for i in np.unique(g)])
    mask=g%5!=0
    for mode in ['localized','neutral']:
        p=fit(feat[mask],y[mask],g[mask],mode).predict_proba(feat[~mask])[:,1]
        print(mode,average_precision_score(y[~mask]==1,p),flush=True)
        np.save(mode+'val.npy',p)
        joblib.dump(fit(feat,y,g,mode),'vision/'+mode+'.joblib',compress=3)
