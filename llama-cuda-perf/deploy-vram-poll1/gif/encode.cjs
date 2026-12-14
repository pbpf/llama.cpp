const fs = require('node:fs'), cp = require('node:child_process')
const id='clip01'
const {frames}=JSON.parse(fs.readFileSync(id+'/timing.json'))
const unique=[]
let last
for(const [ms,file] of frames){
 const data=fs.readFileSync(id+'/'+file)
 if(!last||!last.equals(data)){
  unique.push([Math.round((ms-frames[0][0])/10),file])
  last=data
 }
}
let manifest='ffconcat version 1.0\n'
for(const [i,[tick,file]] of unique.entries()){
 manifest+="file '"+id+'/'+file+"'\noption framerate 100\n"
 if(i+1<unique.length)manifest+='duration '+((unique[i+1][0]-tick)/100).toFixed(2)+'\n'
}
fs.writeFileSync('frames.txt',manifest)
const end=Math.round((frames.at(-1)[0]-frames[0][0])/10)+10
const delay=end-unique.at(-1)[0]
console.log({frames:frames.length,unique:unique.length,seconds:end/100,delay:delay/100})
cp.execFileSync('/usr/bin/ffmpeg',['-nostdin','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i','frames.txt','-filter_complex','[0:v]split[a][b];[a]palettegen=stats_mode=full:reserve_transparent=1[p];[b][p]paletteuse=dither=none:diff_mode=rectangle[v]','-map','[v]','-fps_mode','vfr','-loop','0','-final_delay',String(delay),'-gifflags','+offsetting+transdiff','qwen4-1660ti-8081.gif'],{stdio:'inherit'})
