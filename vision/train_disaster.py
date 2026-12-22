"""Train from exact CIT pair lists. Practice labels are used for scoring only."""
import json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import cv2,joblib
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix
from disaster_classifier import features,MODEL,classify,load_model
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('citdata')
cv2.setNumThreads(1)
def load(split,ids):
    xs=[];ys=[];events=[];pairs=[]
    for k in ids:
        meta=json.loads((root/split/'labels'/f'{k}.json').read_text())['metadata']
        ps=[root/split/'images'/f'{k}_{t}.jpg' for t in ('pre','post')]
        a,b=[cv2.imread(str(p)) for p in ps]
        assert a is not None and b is not None
        xs.append(features(a,b));ys.append(meta['disaster_type']);events.append(meta['disaster']);pairs.append(ps)
    return np.stack(xs),np.array(ys),events,pairs
train=[json.loads(x)['pair_id'] for x in Path('training_pairs.jsonl').read_text().splitlines()]
practice=sorted(p.stem for p in (root/'practice'/'labels').glob('*.json'))
assert len(set(train))==400 and len(set(practice))==40 and not set(train)&set(practice)
x,y,events,_=load('train',train)
xp,yp,ep,paths=load('practice',practice)
estimators=[
 ('trees',ExtraTreesClassifier(n_estimators=450,max_features=.75,min_samples_leaf=1,class_weight='balanced',n_jobs=3,random_state=47)),
 ('svm',make_pipeline(StandardScaler(),SVC(C=8,gamma='scale',probability=True,class_weight='balanced',random_state=47))),
 ('rf',RandomForestClassifier(n_estimators=350,max_features=.5,min_samples_leaf=1,class_weight='balanced',n_jobs=3,random_state=47))
]
m=VotingClassifier(estimators=estimators,voting='soft',weights=[2,2,1])
cv=StratifiedKFold(5,shuffle=True,random_state=47)
scores=cross_val_score(m,x,y,cv=cv,scoring='balanced_accuracy')
m.fit(x,y);joblib.dump(m,MODEL,compress=3)
pred=m.predict(xp)
metrics={'train_pairs':len(train),'practice_pairs':len(practice),'classes':list(m.classes_),
 'training_class_counts':dict(Counter(y.tolist())),'training_balanced_accuracy_cv':scores.tolist(),
 'practice_accuracy':float(accuracy_score(yp,pred)),'practice_balanced_accuracy':float(balanced_accuracy_score(yp,pred)),
 'practice_confusion_matrix':confusion_matrix(yp,pred,labels=m.classes_).tolist(),
 'practice_per_class':classification_report(yp,pred,labels=m.classes_,output_dict=True,zero_division=0),
 'notes':'Practice pairs are disjoint from training pairs but share disaster events. Accuracy is not an unseen-event generalization estimate. No practice reference labels were used as input features or training targets.'}
Path('disaster_metrics.json').write_text(json.dumps(metrics,indent=2))
results={}
for ps in paths:
    a,b=[cv2.imread(str(p)) for p in ps]
    key='-'.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in ps)
    results[key]=classify(a,b)
Path('disaster_predictions.json').write_text(json.dumps(results,separators=(',',':')))
print('Train CV balanced accuracy:',scores.round(3),'practice accuracy:',metrics['practice_accuracy'],'balanced:',metrics['practice_balanced_accuracy'],flush=True)
print(metrics['practice_confusion_matrix'],flush=True)
