from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
import numpy as np,joblib
t=np.load('embeddings.npz')
X,y,g=t['X'],t['y'],t['g']
def fit(mask):
    yy=y[mask]
    w=np.bincount(yy)[yy].astype(float)**(-.64)
    return HistGradientBoostingClassifier(max_iter=75,learning_rate=.085,max_leaf_nodes=15,l2_regularization=2,early_stopping=False,random_state=44).fit(X[mask],yy,sample_weight=w/w.mean())
train=g%5!=0
prob=fit(train).predict_proba(X[~train])
scores=[]
for threshold in np.arange(.30,.76,.05):
    guess=np.where(prob.max(1)>=threshold,prob.argmax(1),4)
    scores.append((f1_score(y[~train],guess,labels=[0,1,2,3],average='macro'),float(threshold)))
print('U-Net aggregation validation',scores,flush=True)
threshold=max(scores)[1]
net=fit(g>=0)
print('Training labels',np.bincount(y),'Threshold',threshold)
joblib.dump((net,threshold),'vision/aggregation.joblib',compress=3)
