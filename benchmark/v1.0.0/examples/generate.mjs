// Original deterministic synthetic examples; no private source data.
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const dir=path.dirname(fileURLToPath(import.meta.url));
const head='model,partition,date,batch,item,horizon,eligible,forecast,observed,ref_1,ref_2,ref_3';
for(const scenario of ['tank_low','air_indicator_high']){
  const lines=[head];
  const high=scenario==='air_indicator_high'; const flip=high?-1:1;
  for(let d=0;d<24;d++)for(let b=0;b<2;b++)for(let i=0;i<12;i++){
    const date='2025-01-'+String(d+1).padStart(2,'0'),partition=d<12?'calibration':'test';
    const z=((d*17+b*7+i*3)%19-9)/10,truth0=10+z,eligible=(d+b+i)%11!==0;
    // A is low error but sign-flips just near the threshold; B is less accurate but preserves sides.
    const a=Math.abs(z)<=.3?10-z:truth0+.02;
    const p={NearThresholdFlip:a,SidePreserving:10+z*2.7,Persistence:truth0+((d+i+2*b)%7-3)*.17};
    const refs=[truth0+((i+d)%5-2)*.09,truth0+((i+b)%7-3)*.11,truth0+((i+2*d+b)%5-2)*.13];
    const transfer=v=>high?50+flip*(v-10)*3:v;
    for(const [m,v] of Object.entries(p))lines.push([m,partition,date,'B'+b,'I'+String(i).padStart(2,'0'),'1',eligible?1:0,transfer(v).toFixed(6),eligible?transfer(truth0).toFixed(6):'',...refs.map(x=>transfer(x).toFixed(6))].join(','));
  }
  fs.writeFileSync(path.join(dir,scenario+'.csv'),lines.join('\n')+'\n');
}
