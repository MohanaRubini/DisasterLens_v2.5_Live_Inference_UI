import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash,randomBytes} from 'node:crypto'
import worker from './web/api.mjs'
const key='test-key',env={OPENROUTER_API_KEY:key,SESSION_SECRET:randomBytes(32).toString('base64')}
const base='http://127.0.0.1:8787'
const imgs=['pre','post'].map(t=>readFileSync('practice/p39237af1_'+t+'.jpg'))
const original=b=>'data:image/jpeg;base64,'+b.toString('base64')
const pairId=xs=>xs.map(b=>createHash('sha256').update(b).digest('hex')).join('-')
const originals=imgs.map(original),ctx={w:1024,h:1024,pairId:pairId(imgs)}
async function request(path,body,context=ctx){
 const response=await worker.fetch(new Request(base+'/api/'+path,{method:'POST',headers:{origin:base,'Content-Type':'application/json'},body:JSON.stringify({...context,...body})}),env)
 return [response.status,await response.json()]
}
const primary='nvidia/nemotron-3.5-super-vl:free',secondary='google/gemma-4-26b-a4b-it:free',third='google/gemma-4-31b-it:free'
const good={before_is_satellite:true,after_is_satellite:true,same_area_apparent:true,usable_for_analysis:true,disaster_type:'wind',disaster_type_confidence:'high',disaster_evidence:'Roof damage',reason:null}
const answer=o=>Response.json({choices:[{finish_reason:'stop',message:{content:JSON.stringify(o)}}]})
let calls=[],mode='fallback',visionCalls=0
const local={disaster_prediction:{disaster_type:'wind',disaster_type_confidence:'medium',disaster_type_score:0.7,disaster_source:'local_cit_classifier',disaster_evidence:'Mock local model result'},image_width:1024,image_height:1024,coordinate_space:'original_after_image_pixels',analysis_status:'complete',buildings:[{building_id:'B1',damage_severity:'major',polygon:[[1,1],[10,1],[10,10]]}]}
globalThis.fetch=async(url,req)=>{
 if(url==='http://127.0.0.1:8765/scenes'){
  visionCalls++;assert.equal(req.headers.Origin,base)
  return mode==='alignment-rejected'?Response.json({error:'Unable to verify registration.'},{status:422}):Response.json(local)
 }
 assert.equal(url,'https://openrouter.ai/api/v1/chat/completions')
 assert.equal(req.headers.Authorization,'Bearer '+key)
 const data=JSON.parse(req.body);calls.push(data.model)
 if(mode==='auth')return new Response(null,{status:401})
 if(mode==='reject')return answer({...good,same_area_apparent:false,reason:'Different areas'})
 if(mode==='fallback')return data.model===primary?new Response(null,{status:503}):answer(good)
 if(mode==='fallback-third')return data.model===third?answer(good):new Response(null,{status:503})
 if(mode==='unknown')return answer({...good,disaster_type:'unknown',disaster_type_confidence:'low'})
 if(typeof data.messages[1].content==='string')return answer({question_type:'count',damage_levels:['major'],region:'top-left',comparison_regions:[]})
 return new Response(null,{status:data.model===primary?503:429})
}
let [status,data]=await request('check',{pair:originals})
assert.equal(status,200);assert.equal(data.guard.validation_source,secondary);assert.deepEqual(calls,[primary,secondary])
mode='fallback-third';calls=[];[status,data]=await request('check',{pair:originals})
assert.equal(status,200);assert.equal(data.guard.validation_source,third);assert.deepEqual(calls,[primary,secondary,third])
mode='unknown';calls=[];[status,data]=await request('check',{pair:originals})
assert.equal(status,200);assert.equal(data.guard.disaster_source,'local_cit_classifier')
for (const [m,code] of [['auth',502],['reject',422]]){
 mode=m;calls=[];[status,data]=await request('check',{pair:originals})
 assert.equal(status,code);assert(!data.recovery);assert.deepEqual(calls,[primary])
}
mode='outage';calls=[]
;[status,data]=await request('check',{pair:originals})
assert.equal(status,503);assert(data.recovery);assert.deepEqual(calls,[primary,secondary,third])
const recovery=data.recovery
;[status,data]=await request('local-check',{originals,recovery:'forged'})
assert.equal(status,409)
;[status,data]=await request('local-check',{originals:[originals[1],originals[0]],recovery})
assert.equal(status,400)
;[status,data]=await request('local-check',{originals,recovery})
assert.equal(status,200);assert.equal(data.guard.validation_source,'local_cit_hash');assert.equal(data.guard.disaster_source,'local_cit_classifier');assert.notEqual(data.guard.disaster_type,'unknown');assert.equal(data.cached.buildings.length,99)
const [qstatus,q]=await request('question',{ticket:data.ticket,scene:data.cached,id:'test',question:'How many major buildings in top-left?'})
assert.equal(qstatus,200);assert.equal(typeof q.result.answer,'number')
// Use a different hash to exercise user-confirmed custom image handling. The
// local vision response is mocked here; the service is tested independently.
const altered=[Buffer.concat([imgs[0],Buffer.from([0])]),imgs[1]]
const custom={...ctx,pairId:pairId(altered)},uploads=altered.map(original)
;[status,data]=await request('check',{pair:uploads},custom);assert.equal(status,503)
const customRecovery=data.recovery
;[status,data]=await request('local-check',{originals:uploads,recovery:customRecovery},custom)
assert.equal(status,400);assert.equal(visionCalls,0)
mode='alignment-rejected'
;[status,data]=await request('local-check',{originals:uploads,recovery:customRecovery,userConfirmed:true},custom)
assert.equal(status,422)
mode='outage'
;[status,data]=await request('local-check',{originals:uploads,recovery:customRecovery,userConfirmed:true},custom)
assert.equal(status,200);assert.equal(data.guard.validation_source,'manual_local');assert.equal(data.guard.disaster_type,'wind');assert.equal(data.guard.disaster_source,'local_cit_classifier');assert.deepEqual(data.cached,local)
console.log('Passed fallback, 503 recovery, exact image hashes, explicit rejection, auth failure, custom confirmation, alignment rejection and question tests.')
