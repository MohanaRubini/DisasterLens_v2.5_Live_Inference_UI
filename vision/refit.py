import numpy as np,joblib
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.metrics import f1_score
def inputs(x,tex):
    # Local decoder statistics only. Exclude full-image features.
    return np.column_stack([x[:,:135],tex])
if __name__=='__main__':
    import sys
    d=np.load('embeddings.npz')
    X=inputs(d['X'],np.load('tex.npy'))
    y=d['y'];g=d['g'];tr=g%5!=0
    def run(train,method):
        yy=y[train]
        wt=np.bincount(yy)[yy].astype(float)**(-.67)
        if method=='forest': m=ExtraTreesClassifier(n_estimators=100,max_features=0.28,min_samples_leaf=8,max_depth=18,n_jobs=3,random_state=248)
        else:m=HistGradientBoostingClassifier(max_iter=85,max_features=.63,learning_rate=.085,max_leaf_nodes=15,l2_regularization=2,early_stopping=False,random_state=89)
        m.fit(X[train],yy,sample_weight=wt/wt.mean())
        if not train.all():
            p=m.predict_proba(X[~train])
            np.save(method+'val.npy',p)
            print(method,f1_score(y[~train],p.argmax(1),average=None),flush=True)
        else:joblib.dump(m,'vision/'+method+'.joblib',compress=3)
    for method in sys.argv[1:]:
        run(tr,method)
        run(g>=0,method)
