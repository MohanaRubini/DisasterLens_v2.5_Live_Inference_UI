import assert from 'node:assert/strict'
import api from './web/api.mjs'
import {readFileSync} from 'node:fs'
import {parseEnv} from 'node:util'
import {randomBytes,createHash} from 'node:crypto'
const env={...parseEnv(readFileSync('.env','utf8')),SESSION_SECRET:randomBytes(32).toString('base64')}
const origin='http://127.0.0.1:8787'
const imgs=['pre','post'].map(t=>readFileSync('practice/p39237af1_'+t+'.jpg'))
const originals=imgs.map(b=>'data:image/jpeg;base64,'+b.toString('base64'))
const ctx={w:1024,h:1024,pairId:imgs.map(b=>createHash('sha256').update(b).digest('hex')).join('-')}
async function request(path,body){
 const r=await api.fetch(new Request(origin+'/api/'+path,{method:'POST',headers:{origin,'Content-Type':'application/json'},body:JSON.stringify({...ctx,...body})}),env)
 return [r.status,await r.json()]
}
let [status,check]=await request('check',{pair:originals})
console.log('Image check:',status,check.guard?.validation_source||'availability error')
if(status===503){
 assert(check.recovery)
 ;[status,check]=await request('local-check',{originals,recovery:check.recovery})
 console.log('Local recovery:',status,check.guard?.validation_source)
}
assert.equal(status,200)
assert.equal(check.cached.buildings.length,99)
const [qStatus,answer]=await request('question',{ticket:check.ticket,scene:check.cached,id:'smoke',question:'How many major damaged buildings are in the top-left quadrant?'})
console.log('Live question:',qStatus,answer.result||answer.error)
assert.equal(qStatus,200)
assert.equal(typeof answer.result.answer,'number')
