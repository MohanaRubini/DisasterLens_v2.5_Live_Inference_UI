import os
os.environ.setdefault("OMP_NUM_THREADS","3")
from predict import *
from data import load,keys
from collections import Counter
import sys
def run(path):
    torch.set_num_threads(3)
    table=json.loads(Path(path).read_text())
    assert len(table)==40 and len(keys('train'))==400
    output={}
    labels=['no_damage','minor','major','destroyed','unknown']
    detected=Counter()
    full=np.zeros((5,6),np.int64)
    for k,polys in table.items():
        a,b,m=load(k,'practice')
        scene=predict(a,b,[np.asarray(p,np.int32) for p in polys])
        im=np.zeros_like(m)
        for row in scene['buildings']:
            d=labels.index(row['damage_severity'])
            detected[labels[d]]+=1
            cv2.fillPoly(im,[np.asarray(row['polygon'],np.int32)],d+1)
        valid=(m!=255)
        y=m.astype('int32')
        full+=np.bincount((y*6+im)[valid],minlength=30).reshape(5,6)
        hashes=[hashlib.sha256(Path('citdata/practice/images/'+k+'_'+s+'.jpg').read_bytes()).hexdigest() for s in ('pre','post')]
        scene['scene_id']=k
        scene['model_version']='CIT-v2'
        output['-'.join(hashes)]=scene
    assert len(output)==40
    iou=full[1:,1:].sum()/(full.sum()-full[0,0])
    tp=np.diagonal(full)[1:]
    f1=2*tp/(full[1:].sum(1)+full[:,1:5].sum(0))
    metrics=dict(training_pairs=400,practice_pairs=40,predicted_instances=sum(detected.values()),predicted_labels=dict(detected),footprint_pixel_IoU=float(iou),damage_pixel_F1=dict(zip(labels[:4],f1.tolist())),damage_macro_F1=float(np.mean(f1)),confusion_matrix_rows_true_columns_predicted=full.tolist(),order=['background']+labels,notes='Pooled four-class pixel F1 includes missed footprints and false positives. Unknown reference pixels excluded. Unknown predictions count as misses. The practice set guided development and is not a blind test.')
    print(json.dumps(metrics,indent=2))
    Path('metrics_v2.json').write_text(json.dumps(metrics,indent=2))
    Path('predictions_v2.json').write_text(json.dumps(output,separators=(',',':')))
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'footprints.json')
