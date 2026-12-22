// Restricted, deterministic interpretation. Answers still use predicted building
// records. Unknown wording abstains. No reference answer or disaster labels.
const all=['no_damage','minor','major','destroyed'],damaged=all.slice(1)
const unsupported=()=>({question_type:'unsupported',damage_levels:[],region:null,comparison_regions:[]})
const make=(question_type,damage_levels,region=null,comparison_regions=[])=>({question_type,damage_levels,region,comparison_regions})
const classes={
 'undamaged': ['no_damage'],'no damage':['no_damage'],'not damaged':['no_damage'],
 'minor':['minor'],'minor damage':['minor'],'minor damaged':['minor'],'slightly damaged':['minor'],
 'major':['major'],'major damage':['major'],'major damaged':['major'],'severe damage':['major'],'severely damaged':['major'],
 'destroyed':['destroyed'],'fully destroyed':['destroyed'],'damaged':damaged,'damage':damaged,
 'all':all,'total':all,'':all
}
function normalize(value){
 return value.toLowerCase().trim().replace(/\s*\(minor\s*,\s*major\s*(?:,\s*)?(?:or|and)\s*destroyed\)\s*/g,' ').replace(/\b(top|bottom)\s+(left|right)\b/g,'$1-$2').replace(/[?.!]+$/,'').replace(/\s+/g,' ').trim()
}
export function parseOffline(question){
 const q=normalize(question)
 if(/^(what (kind|type) of disaster (is visible|occurred|is shown|happened|is this)|what disaster (occurred|happened|is shown|is this)|identify (?:the )?disaster(?: type)?|classify (?:the )?disaster(?: type)?|what caused the building damage|what is (?:the )?disaster type|what (?:kind|type) of disaster|which disaster (?:occurred|happened|is shown)|disaster type)$/.test(q))return make('disaster_type',[])
 if(/^which quadrant (?:of the image )?(?:has the most|contains the largest number of|has the highest number of) damaged buildings$/.test(q))return make('most_damaged_quadrant',damaged)
 const half=q.match(/^(?:is the (left|right|top|bottom) half(?: of the image)? more damaged than the (left|right|top|bottom) half|does the (left|right|top|bottom) half(?: of the image)? have more damaged buildings than the (left|right|top|bottom) half)$/)
 if(half){
  const a=half[1]||half[3],b=half[2]||half[4]
  if(({left:'right',right:'left',top:'bottom',bottom:'top'})[a]===b)return make('compare_halves',damaged,null,[a,b])
  return unsupported()
 }
 let s=q.replace(/^(?:how many |count (?:the |all of the )?)/,'')
 if(s===q)return unsupported()
 let region='whole'
 const tail=s.match(/ (?:in|within|on) (?:the )?(top-left|top-right|bottom-left|bottom-right|left|right|top|bottom)(?: quadrant| half| region)?(?: of the image)?$/)
 if(tail){region=tail[1];s=s.slice(0,tail.index)}
 else s=s.replace(/ (?:in|within|across) (?:the )?(?:whole |entire )?(?:image|scene)$/,'')
 s=s.replace(/ are(?: there)?$/,'')
 let m=s.match(/^(.*?)\s*buildings(?: (?:are classified as|are|have|with|having) (.+))?$/)
 if(!m)return unsupported()
 const before=m[1].trim(),after=(m[2]||'').trim()
 if(before&&after)return unsupported()
 const label=before||after
 if(!Object.hasOwn(classes,label))return unsupported()
 return make('count',classes[label],region)
}
