import assert from 'node:assert/strict'
import fs from 'node:fs'
import {createHash} from 'node:crypto'
import api from './web/api.mjs'
const base='http://127.0.0.1:8787',env={SESSION_SECRET:Buffer.from(crypto.getRandomValues(new Uint8Array(32))).toString('base64')}
const pair=['pre','post'].map(p=>fs.readFileSync('practice/p39237af1_'+p+'.jpg'))
const pairId=pair.map(b=>createHash('sha256').update(b).digest('hex')).join('-')
const cached=JSON.parse(fs.readFileSync('predictions_v2.json'))[pairId]
assert(cached)
const scene={image_width:1024,image_height:1024,coordinate_space:'original_after_image_pixels',analysis_status:'complete',buildings:[],disaster_prediction:{disaster_type:'wind',disaster_type_confidence:'low',disaster_type_score:0.51,disaster_source:'local_cit_classifier'}}
let calls=0
globalThis.fetch=async(url,opts)=>{
 if(url.endsWith('/health'))return Response.json({ready:true,models:['Mask2Former','U-Net'],expected:2})
 assert.equal(url,'http://127.0.0.1:8765/scenes')
 assert.equal(opts.headers.Origin,base)
 calls++
 return Response.json(scene)
}
const run=(path,data)=>api.fetch(new Request(base+'/api/'+path,data?{method:'POST',headers:{origin:base,'content-type':'application/json'},body:JSON.stringify(data)}:{}),env)
assert((await(await run('vision-status')).json()).ready)
const body={w:1024,h:1024,pairId,originals:pair.map(b=>'data:image/jpeg;base64,'+b.toString('base64')),localOnly:true,userConfirmed:true}
assert.equal((await run('fresh',{...body,userConfirmed:false})).status,400)
const r=await run('fresh',body);assert.equal(r.status,200)
const out=await r.json();assert.equal(out.source,'fresh_local');assert.equal(calls,1);assert.equal(out.scene.buildings.length,0)
assert.equal(out.guard.disaster_type,'wind')
assert.equal((await run('fresh',{...body,pairId:'bad'})).status,400)
console.log('Fresh inference bypasses cached practice data, checks model readiness, rejects unconfirmed and mismatched pairs.')
