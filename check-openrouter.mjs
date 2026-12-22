import {readFileSync,existsSync} from 'node:fs'
import {parseEnv} from 'node:util'
const file=new URL('./.env',import.meta.url)
const conf=existsSync(file)?parseEnv(readFileSync(file,'utf8')):{}
const key=(process.env.OPENROUTER_API_KEY||conf.OPENROUTER_API_KEY||'').trim()
if(!key){console.error('Missing OPENROUTER_API_KEY in .env');process.exit(1)}
const model='nvidia/nemotron-3.5-super-vl:free'
try {
 const r=await fetch('https://openrouter.ai/api/v1/chat/completions',{
  method:'POST',redirect:'error',
  headers:{Authorization:'Bearer '+key,'Content-Type':'application/json'},
  signal:AbortSignal.timeout(60000),
  body:JSON.stringify({model,temperature:0,reasoning:{enabled:false},max_tokens:128,messages:[{role:'user',content:'Reply with one word: OK'}]})
 })
 const body=await r.json()
 if(!r.ok||body.error){
  console.error('OpenRouter request failed (HTTP '+r.status+').')
  if(r.status===401||r.status===403)console.error('Verify or replace the key in .env.')
  else if(r.status===429)console.error('Rate limited. Wait and retry.')
  else console.error('Check your OpenRouter account and model availability.')
  process.exitCode=1
 }else if(typeof body.choices?.[0]?.message?.content!=='string'||!body.choices[0].message.content.trim()){
  console.error('OpenRouter returned no text. Retry.');process.exitCode=1
 }else{
  console.log('OpenRouter live request succeeded.')
  console.log('Model: '+model)
 }
}catch{console.error('Could not reach OpenRouter. Check your network or retry.');process.exitCode=1}
