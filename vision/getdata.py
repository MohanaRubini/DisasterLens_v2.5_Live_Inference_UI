from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,json,time,random
root='https://huggingface.co/datasets/Tarakeshwaran/CIT_Hackathon_PS04_aerial'
def fetch(f):
 p=Path('citdata')/f
 p.parent.mkdir(exist_ok=True,parents=True)
 if p.exists() and p.stat().st_size>5:return
 for n in range(3):
  if subprocess.run(['curl','-sLf','--max-time','40',root+'/resolve/91b2e8a626a5749085577fd1b766dbb0d02c492e/'+f,'-o',str(p)+'.tmp']).returncode==0:
   Path(str(p)+'.tmp').replace(p);return
  time.sleep(2**n)
 raise RuntimeError('Download failed for '+f)
if __name__=='__main__':
 from data import keys
 ids={'train':[json.loads(line)['pair_id'] for line in Path('training_pairs.jsonl').read_text().splitlines()], 'practice':list(json.loads(Path('footprints.json').read_text()))}
 assert len(set(ids['train']))==400 and len(set(ids['practice']))==40 and set(ids['train']).isdisjoint(ids['practice'])
 files=[split+'/'+f for split,scene_ids in ids.items() for k in scene_ids for f in ['images/'+k+'_pre.jpg','images/'+k+'_post.jpg','labels/'+k+'.json']]
 with ThreadPoolExecutor(8) as ex:
  for i,_ in enumerate(ex.map(fetch,files),1):
   if i%50==0:print(i)
 for split in ids:
  assert keys(split)==sorted(ids[split]), 'Unexpected files or missing pairs in '+split
  print(split,len(keys(split)))
