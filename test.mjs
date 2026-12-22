import assert from 'node:assert/strict'
import fs from 'node:fs'
import worker from './web/api.mjs'
const base='https://demo.test',env={SESSION_SECRET:Buffer.from(crypto.getRandomValues(new Uint8Array(32))).toString('base64')}
async function run(path,data){
 let h={origin:base,'Content-Type':'application/json'}
 return worker.fetch(new Request(base+path,{headers:h,...data?{method:'POST',body:JSON.stringify(data)}:{}}),env)
}
let html=await(await run('/')).text()
new Function(html.split('<script>')[1].split('</script>')[0])
assert(!html.includes(env.SESSION_SECRET))
assert(html.includes('Nemotron 3.5 Super VL'))
assert(!/qwen/i.test(html))
assert(html.includes('NVIDIA logs previews'))
assert.equal((await(await run('/api/status')).json()).model,'nvidia/nemotron-3.5-super-vl:free')
let mock,check
globalThis.fetch=async (url,req)=>{
 let data=JSON.parse(req.body)
 assert.equal(req.headers.Authorization,'Bearer hidden-key')
 assert.equal(data.model,'nvidia/nemotron-3.5-super-vl:free')
 assert.equal(url,'https://openrouter.ai/api/v1/chat/completions')
 assert.deepEqual(data.reasoning,{enabled:false})
 const content=data.messages[1].content
 if(Array.isArray(content)){
  assert.deepEqual(content.map(x=>x.type),['text','image_url','image_url'])
  assert.deepEqual(content.slice(1).map(x=>x.image_url.url),body.pair)
 }else assert.equal(content,'count')
 if(mock===429)return new Response(null,{status:429})
 return Response.json({choices:[{finish_reason:'stop',message:{content:JSON.stringify(mock)}}]})
}
env.OPENROUTER_API_KEY='hidden-key'
assert.equal((await(await run('/api/status')).json()).connected,true)
const body={w:1024,h:1024,pairId:'abc',pair:['data:image/jpeg;base64,df','data:image/jpeg;base64,bx']}
mock={before_is_satellite:true,after_is_satellite:false,same_area_apparent:true,usable_for_analysis:true,disaster_type:'wind',disaster_type_confidence:'high',disaster_evidence:'debris',reason:null}
assert.equal((await run('/api/check',body)).status,422)
mock.after_is_satellite=true
let {ticket}=await(await run('/api/check',body)).json()
assert(ticket)
const scene={coordinate_space:'original_after_image_pixels',image_width:1024,image_height:1024,analysis_status:'complete',buildings:[{building_id:'A',damage_severity:'minor',polygon:[[500,300],[540,300],[540,340],[500,340]]}]}
const request={...body,ticket,id:'q2',scene,question:'count'}
const ask=async()=>await(await run('/api/question',request)).json()
mock={question_type:'count',damage_levels:['minor'],region:'top-right',comparison_regions:[]}
assert.deepEqual((await ask()).result,{id:'q2',answer:1,region:[500,300,541,341]})
mock.region='top-left'
assert.deepEqual((await ask()).result,{id:'q2',answer:0,region:[0,0,512,512]})
mock={...mock,question_type:'compare_halves',comparison_regions:['left','right'],region:null}
assert.equal((await ask()).result.answer,'no')
mock.comparison_regions.reverse()
assert.equal((await ask()).result.answer,'yes')
mock={...mock,question_type:'most_damaged_quadrant',comparison_regions:[]}
assert.equal((await ask()).result.answer,'top-right')
scene.buildings.push({...scene.buildings[0],building_id:'B',damage_severity:'unknown'})
assert.equal((await ask()).result.region,null)
mock={...mock,question_type:'disaster_type',damage_levels:[]}
assert.equal((await ask()).result.answer,'wind')
request.benchmark=true
assert.deepEqual((await ask()).result.region,[0,0,1024,1024])
mock.answer=42
assert.match((await ask()).error,/invalid/)
mock=429
let offline=await ask();assert.equal(offline.query_source,'local_outage');assert.match(offline.info,/OpenRouter unavailable/)
const cached=JSON.parse(fs.readFileSync('predictions_v2.json'))
for(const s of Object.values(cached))assert.equal((await run('/api/records',{...body,scene:s,ticket})).status,200)
console.log('Local API, guardrails, comparison, abstention, query and API tests passed. Scenes validated:',Object.keys(cached).length)

assert.equal(Object.keys(cached).length,40)
for (const [pairId,record] of Object.entries(cached)){
 const hashes=[]
 for (const part of ['pre','post']){
  const res=await run('/practice/'+record.scene_id+'_'+part+'.jpg')
  assert.equal(res.status,200)
  hashes.push(Buffer.from(await crypto.subtle.digest('SHA-256',await res.arrayBuffer())).toString('hex'))
 }
 assert.equal(hashes.join('-'),pairId)
 assert.deepEqual((await(await run('/api/preview',{w:1024,h:1024,pairId})).json()).record,record)
}
console.log('All 80 practice image files match their prediction records.')
