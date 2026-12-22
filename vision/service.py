from http.server import HTTPServer,BaseHTTPRequestHandler
import json,io,sys,base64,os
os.environ.setdefault("OMP_NUM_THREADS","3")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
from predict import process,segmenter,damage_model,aggregator
from disaster_classifier import classify,load_model
from ensemble import roofnet,trees
MODELS = [("Mask2Former segmentation",segmenter),("U-Net damage features",damage_model),("Damage aggregation",aggregator),("Roof classifier",roofnet),*[(f"Damage classifier ({tag})",lambda tag=tag:trees(tag)) for tag in ["hist","forest","specialist","localized","neutral"]],("Disaster type classifier",load_model)]
loaded=[]
def preload():
    for name,loader in MODELS:
        print("Loading "+name+" ...",flush=True)
        loader()
        loaded.append(name)
        print("Loaded "+name,flush=True)
origin='http://127.0.0.1:8787'
def read(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.size!=(1024,1024):raise ValueError('Use 1024 × 1024 tiles.')
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))[:,:,::-1].copy()
class Handler(BaseHTTPRequestHandler):
    def respond(self,status,payload):
        self.send_response(status)
        self.send_header('Access-Control-Allow-Origin',origin)
        self.send_header('Access-Control-Allow-Methods','POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers','Content-Type')
        self.send_header('Access-Control-Allow-Private-Network','true')
        self.send_header('Content-Type','application/json')
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())
    def do_GET(self):
        if self.path!="/health":return self.respond(404,{"error":"Unknown route"})
        self.respond(200,{"ready":len(loaded)==len(MODELS),"models":loaded,"expected":len(MODELS)})
    def do_OPTIONS(self):self.respond(200,{})
    def do_POST(self):
        if self.headers.get('Origin')!=origin or self.path!='/scenes' or self.headers.get_content_type()!='application/json':
            return self.respond(403,dict(error='Open the local DisasterLens dashboard first.'))
        try:
            n=int(self.headers['Content-Length'])
            if n>24000000:raise ValueError('Pair too large.')
            d=json.loads(self.rfile.read(n))
            a,b=[read(base64.b64decode(d[k].split(',')[1],validate=True)) for k in ['before','after']]
            scene=process(a,b)
            scene["disaster_prediction"]=classify(a,b)
            self.respond(200,scene)
        except ValueError as e:self.respond(422,dict(error=str(e)))
        except Exception:self.respond(500,dict(error='Vision inference failed. Check model files and images.'))
if __name__=='__main__':
    if len(sys.argv)==3:
        a,b=[read(Path(path).read_bytes()) for path in sys.argv[1:]]
        scene=process(a,b)
        scene['disaster_prediction']=classify(a,b)
        Path('scene.json').write_text(json.dumps(scene))
        print('Created scene.json')
    else:
        print('Loading Mask2Former and U-Net. First run downloads the pretrained Mask2Former weights.')
        preload()
        print('Ready. All segmentation and classification models loaded. Keep this window open.')
        HTTPServer(('127.0.0.1',8765),Handler).serve_forever()
