import numpy as np,joblib
from sklearn.ensemble import HistGradientBoostingClassifier as Boost,ExtraTreesClassifier
from sklearn.metrics import f1_score
from pathlib import Path
def specialize(X,T):
    # Compare each footprint to a robust local image reference
    base=np.column_stack([X[:,:71],T[:,:96]])
    if not len(base):return
    return np.column_stack([base,T[:,96:],X[:,71:135],base-base.mean(0),(base-base.mean(0))/(base.std(0)+.01)])
def fit(X,y):
    out=[]
    for n,(mask,target) in enumerate([(y>=0,y!=0),((y==1)|(y==2),y==2)]):
        yy=target[mask].astype(int)
        f=Boost(max_iter=95,learning_rate=.075,max_features=.45,max_leaf_nodes=11,min_samples_leaf=12,l2_regularization=2.,early_stopping=False,random_state=n+73)
        wt=np.bincount(yy)[yy].astype(float)**(-.65)
        out.append(f.fit(X[mask],yy,sample_weight=wt/wt.mean()))
    return out
def probabilities(models,X):
    return np.column_stack([f.predict_proba(X)[:,1] for f in models])
if __name__=='__main__':
    db=np.load('embeddings.npz');g=db['g'];t=np.load('tex.npy');y=db['y']
    feat=np.vstack([specialize(db['X'][g==i],t[g==i]) for i in np.unique(g)])
    mask=g%5!=0
    p=probabilities(fit(feat[mask],y[mask]),feat[~mask]);np.save('specval.npy',p)
    print('validation shape',p.shape,flush=True)
    m=fit(feat,y);joblib.dump(m,'vision/specialist.joblib',compress=3)
