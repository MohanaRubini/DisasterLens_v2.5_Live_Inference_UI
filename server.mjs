// Single-user local server. No static directory is exposed.
import {createServer} from 'node:http'
import {readFileSync,existsSync} from 'node:fs'
import {parseEnv} from 'node:util'
import {randomBytes} from 'node:crypto'
import {spawn} from 'node:child_process'
import api from './web/api.mjs'

const envFile=new URL('./.env',import.meta.url)
const config=existsSync(envFile)?parseEnv(readFileSync(envFile,'utf8')):{}
const env={
  SESSION_SECRET: randomBytes(32).toString('base64'),
  OPENROUTER_API_KEY: (process.env.OPENROUTER_API_KEY||config.OPENROUTER_API_KEY||'').trim(),
  OPENROUTER_FALLBACK_VISION_MODEL: (process.env.OPENROUTER_FALLBACK_VISION_MODEL||config.OPENROUTER_FALLBACK_VISION_MODEL||'').trim()
}
const host='127.0.0.1',port=8787,origin='http://'+host+':'+port
const server=createServer(async(req,res)=>{
  const fail=(status,error)=>{
    res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'})
    res.end(JSON.stringify({error}))
  }
  try{
    if(req.headers.host!==host+':'+port || (req.headers.origin && req.headers.origin!==origin))return fail(403,'Use '+origin)
    if(!['GET','POST'].includes(req.method)||!req.url.startsWith('/')||req.url.startsWith('//'))return fail(400,'Invalid request.')
    const chunks=[]
    let size=0
    for await(const part of req){
      size+=part.length
      if(size>24000000)return fail(413,'Request too large.')
      chunks.push(part)
    }
    const request=new Request(origin+req.url,{
      method:req.method, headers:req.headers,
      body:req.method==='POST'?Buffer.concat(chunks):undefined
    })
    const result=await api.fetch(request,env)
    res.writeHead(result.status,{...Object.fromEntries(result.headers),'X-Frame-Options':'DENY','Cross-Origin-Resource-Policy':'same-origin'})
    res.end(Buffer.from(await result.arrayBuffer()))
  }catch{fail(500,'Local server error. Check the installation and restart the app.')}
})
server.on('error',e=>{
  console.error(e.code==='EADDRINUSE'?'Port 8787 is busy. Stop the previous process or visit '+origin:e.message)
  process.exitCode=1
})
server.listen(port,host,()=>{
  console.log('DisasterLens ready at '+origin)
  console.log(env.OPENROUTER_API_KEY?'OpenRouter key loaded.':'Practice mode. Add an OpenRouter key to .env to activate Nemotron.')
  if(process.argv.includes('--open')&&process.platform==='win32'){
    spawn('rundll32.exe',['url.dll,FileProtocolHandler',origin],{stdio:'ignore'}).on('error',()=>console.log('Open '+origin))
  }
})
