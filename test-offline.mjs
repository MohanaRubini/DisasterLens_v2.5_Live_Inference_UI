import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash,randomBytes} from 'node:crypto'
import {parseOffline} from './web/offline-query.mjs'
import api from './web/api.mjs'
const rows=JSON.parse(readFileSync('web/ui.html','utf8').match(/const practiceRows=(\[.*\])/)[1])
const all=['no_damage','minor','major','destroyed']
assert.deepEqual(parseOffline('How many major damaged buildings are in the top-left quadrant?'),{question_type:'count',damage_levels:['major'],region:'top-left',comparison_regions:[]})
assert.deepEqual(parseOffline('How many buildings are in the image?').damage_levels,all)
assert.deepEqual(parseOffline('Is the bottom half of the image more damaged than the top half?').comparison_regions,['bottom','top'])
assert.equal(parseOffline('How many people lived in destroyed buildings?').question_type,'unsupported')
assert.equal(parseOffline('How many undamaged buildings will need reconstruction next year?').question_type,'unsupported')
const origin='http://127.0.0.1:8787',env={SESSION_SECRET:randomBytes(32).toString('base64'),OPENROUTER_API_KEY:'mock-key'}
const cached=JSON.parse(readFileSync('predictions_v2.json','utf8'))
const disaster=JSON.parse(readFileSync('disaster_predictions.json','utf8'))
let external=0
globalThis.fetch=async()=>{external++;return new Response(null,{status:503})}
async function req(path,data,context){
 const r=await api.fetch(new Request(origin+'/api/'+path,{method:'POST',headers:{origin,'Content-Type':'application/json'},body:JSON.stringify({...context,...data})}),env)
 return [r.status,await r.json()]
}
let count=0,unsupported=0
for(const [pairId,record] of Object.entries(cached)){
 const imgs=['pre','post'].map(t=>readFileSync('practice/'+record.scene_id+'_'+t+'.jpg'))
 const hash=imgs.map(b=>createHash('sha256').update(b).digest('hex')).join('-')
 assert.equal(hash,pairId)
 const originals=imgs.map(b=>'data:image/jpeg;base64,'+b.toString('base64'))
 const ctx={w:1024,h:1024,pairId}
 const [status,verified]=await req('local-check',{originals,localOnly:true},ctx)
 assert.equal(status,200)
 assert.equal(verified.guard.validation_source,'local_cit_hash')
 assert.equal(verified.guard.disaster_type,disaster[pairId].disaster_type)
 assert.equal(verified.guard.disaster_source,'local_cit_classifier')
 const [dStatus,dAnswer]=await req('question',{ticket:verified.ticket,localOnly:true,scene:record,id:'disaster',question:'What kind of disaster is visible?'},ctx)
 assert.equal(dStatus,200);assert.equal(dAnswer.result.answer,disaster[pairId].disaster_type);assert.deepEqual(dAnswer.result.region,[0,0,1024,1024])
 assert.deepEqual(verified.cached,record)
 for(const row of rows.filter(x=>x.pair_id===record.scene_id)){
  const [code,answer]=await req('question',{ticket:verified.ticket,localOnly:true,scene:record,id:row.id,question:row.question},ctx)
  assert.equal(code,200);assert.equal(answer.query_source,'local_rules')
  const expected=/hospital|next year|people lived/.test(row.question)
  assert.equal(answer.query.question_type==='unsupported',expected)
  if(expected){assert.equal(answer.result.answer,'cannot be determined');assert.equal(answer.result.region,null);unsupported++}
  count++
 }
}
assert.equal(count,rows.length);assert.equal(external,0)
console.log('Offline disaster-classification questions answered for all 40 pairs. Image verification for 40 pairs; all',count,'practice questions processed with zero external calls;',unsupported,'unsupported questions abstained.')
const [pairId,record]=Object.entries(cached).find(([k,s])=>s.scene_id==='p39237af1')
const ctx={w:1024,h:1024,pairId}
const originals=['pre','post'].map(t=>'data:image/jpeg;base64,'+readFileSync('practice/'+record.scene_id+'_'+t+'.jpg').toString('base64'))
const [,v]=await req('local-check',{originals,localOnly:true},ctx)
const q={ticket:v.ticket,scene:record,id:'test-outage',question:'How many major damaged buildings are in the top-left quadrant?'}
const [code,a]=await req('question',q,ctx)
assert.equal(code,200);assert.equal(a.query_source,'local_outage');assert.equal(typeof a.result.answer,'number');assert.equal(external,1)
globalThis.fetch=async()=>new Response(null,{status:401})
const [bad]=await req('question',q,ctx);assert.equal(bad,502)
console.log('Automatic text-503 recovery passed; credential error is still reported honestly.')
