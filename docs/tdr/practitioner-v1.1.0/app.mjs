/* Practitioner UI, CC0. Uses the unchanged benchmark v1.0.0 engine. */
import {audit,parseCSV} from '../v1.0.0/tdr.mjs';
import {SIMPLE,DEMO,readInput,toRecords,csvEncode,resultCSV} from './io.mjs';
const $=id=>document.getElementById(id), MAX_GRID=500;
let rows=DEMO.map(r=>r.map(String)),latest=null,serial=0;
const meta={manual:[10,'low','Editable synthetic teaching example. Not observed field evidence.'],custom:[null,null,'Your local file: use either the 7-column simple or 12-column full format.'],tank_low:[10,'low','Original synthetic tank fixture; not empirical evidence.'],air_indicator_high:[50,'high','Sign/scale transform of synthetic tank; not independent evidence.'],uci_co_day_ahead:[2,'high','Real open UCI CO observations, April–May 2004; three prior-day baselines. Illustrative threshold only.']};
function invalidate(){serial++;latest=null;$('download-csv').disabled=$('download-json').disabled=true;$('results').replaceChildren();$('summary').replaceChildren();$('interpretation').textContent='';$('status').textContent='';$('status').className='';$('run').disabled=false;}
function download(name,text,type='text/csv'){const url=URL.createObjectURL(new Blob([text],{type}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function renderGrid(){
 const body=$('grid');body.replaceChildren();
 rows.forEach((r,i)=>{const tr=document.createElement('tr');r.forEach((v,j)=>{const td=document.createElement('td'),inp=document.createElement(j===0?'select':'input');
  if(j===0){for(const val of ['calibration','test']){const o=document.createElement('option');o.value=o.textContent=val;inp.append(o);}}
  else {inp.type=j===1?'date':j>=3?'number':'text';if(j>=3)inp.step='any';}
  inp.value=v;inp.setAttribute('aria-label',SIMPLE[j]+' row '+(i+1));inp.addEventListener('input',()=>{rows[i][j]=inp.value;invalidate();});
  inp.addEventListener('paste',ev=>{const text=ev.clipboardData?.getData('text/plain');if(!text||!text.includes('\t'))return;ev.preventDefault();try{
    const pasted=text.trimEnd().split(/\r?\n/).map(line=>line.split('\t'));
    const header=pasted[0].map(x=>x.trim());let off=j,start=i;
    if(header.length===7&&header.every((x,k)=>x===SIMPLE[k])){pasted.shift();off=0;start=0;}
    if(start+pasted.length>MAX_GRID||pasted.some(a=>off+a.length>7))throw Error('Paste no more than 500 rows and seven grid columns.');
    // Validate types before displaying; do not silently erase malformed dates or numbers.
    for(const a of pasted)for(const [k,v0] of a.entries()){const v=v0.trim(),col=off+k;if(col===0&&!['calibration','test'].includes(v))throw Error('Partition must be calibration or test.');if(col===1&&!/^\d{4}-\d{2}-\d{2}$/.test(v))throw Error('Paste dates as YYYY-MM-DD.');if(col>=3&&v!==''&&!Number.isFinite(Number(v)))throw Error('Numeric columns require finite numbers.');}
    for(const [n,a] of pasted.entries()){while(rows.length<=start+n)rows.push(['test','','','','','','']);for(const [k,v] of a.entries())rows[start+n][off+k]=v.trim();}
    invalidate();renderGrid();
  }catch(e){$('grid-count').textContent=e.message;}});
  td.append(inp);tr.append(td);});
 const td=document.createElement('td'),b=document.createElement('button');b.type='button';b.className='secondary';b.textContent='Remove';b.setAttribute('aria-label','Remove row '+(i+1));b.onclick=()=>{rows.splice(i,1);invalidate();renderGrid();};td.append(b);tr.append(td);body.append(tr);});
 $('grid-count').textContent=rows.length+' rows · max '+MAX_GRID;
 $('add-row').disabled=rows.length>=MAX_GRID;
}
function choose(){invalidate();const src=$('example').value,m=meta[src];$('provenance').textContent=m[2];$('file-label').hidden=src!=='custom';$('manual-area').hidden=src!=='manual';$('simple-opts').hidden=!['manual','custom'].includes(src);if(m[0]!==null){$('threshold').value=m[0];$('direction').value=m[1];}}
$('example').addEventListener('change',choose);$('file').addEventListener('change',invalidate);
for(const id of ['modelA','modelB','horizon','threshold','direction','quota','ratio','method','mode'])$(id).addEventListener('input',invalidate);
$('load-demo').onclick=()=>{rows=DEMO.map(r=>r.map(String));invalidate();renderGrid();};
$('clear-grid').onclick=()=>{rows=[];invalidate();renderGrid();};
$('add-row').onclick=()=>{if(rows.length<MAX_GRID){rows.push(['test','','','','','','']);invalidate();renderGrid();}};
$('export-input').onclick=()=>download('TDR_Bench_input.csv','\uFEFF'+csvEncode([SIMPLE,...rows.map(r=>r.map((v,j)=>j>=3&&String(v).trim()!==''?Number(v):v))],{safe:true}));
const fmt=x=>x===null?'—':Number(x).toFixed(3);
function appendCell(tr,value,highlight=false){const td=document.createElement('td');td.textContent=value;if(highlight)td.className='best';tr.append(td);}
function renderResults(r){
 let sentences=[];
 for(const horizon of r.reversals){const g=r.rows.filter(x=>x.horizon===horizon.horizon),mae=Math.min(...g.map(x=>x.MAE)),loss=Math.min(...g.map(x=>x.loss_1000));
  const mw=g.filter(x=>Math.abs(x.MAE-mae)<=1e-12).map(x=>x.model).join(', '),lw=g.filter(x=>Math.abs(x.loss_1000-loss)<=1e-12).map(x=>x.model).join(', ');
  const div=document.createElement('div');div.className='pill';const strong=document.createElement('strong');strong.textContent=lw;div.append(strong,document.createTextNode('Lowest decision loss · horizon '+horizon.horizon+' · '+fmt(loss)+' per 1,000 eligible'));$('summary').append(div);
  const a=document.createElement('div');a.className='pill';const b=document.createElement('strong');b.textContent=mw;a.append(b,document.createTextNode('Lowest forecast MAE · '+fmt(mae)));$('summary').append(a);
  sentences.push('Horizon '+horizon.horizon+': '+horizon.reversals+' strict reversals among '+(horizon.pairs-horizon.ties)+' non-tied model pairs. '+(mw!==lw?'Accuracy and decision-loss winners differ.':'The listed winners coincide.'));
  if(g.some(x=>x.scored_issued===0))sentences.push('Warning: at least one model issued no scored decisions; zero loss is not evidence of useful decisions.');
  for(const z of g){const tr=document.createElement('tr');[z.model,z.horizon,fmt(z.MAE),fmt(z.RMSE),z.eligible,z.issued+' / '+z.candidates,z.scored_issued+' / '+z.eligible,z.missed,z.false_alarms,fmt(z.cost),fmt(z.loss_1000)].forEach((v,i)=>appendCell(tr,v,i===2&&Math.abs(z.MAE-mae)<=1e-12||i===10&&Math.abs(z.loss_1000-loss)<=1e-12));$('results').append(tr);}
 }
 $('interpretation').textContent=sentences.join(' ');
}
async function run(){
 invalidate();const token=serial;$('run').disabled=true;$('status').textContent='Running audit…';
 try{
 const src=$('example').value,opts={horizon:$('horizon').value,modelA:$('modelA').value,modelB:$('modelB').value};let records,label;
 if(src==='manual'){records=toRecords([SIMPLE,...rows],opts);label='editable table';}
 else if(src==='custom'){const f=$('file').files[0];({records,label}=await readInput(f,opts));}
 else{const res=await fetch(new URL('../v1.0.0/examples/'+src+'.csv',import.meta.url));if(!res.ok)throw Error('Example could not be loaded.');records=parseCSV(await res.text());label=src;}
 if(token!==serial)return;
 const quota=$('quota').value;if(quota.trim()==='')throw Error('Enter the release budget percentage.');
 latest=audit(records,{threshold:$('threshold').value,direction:$('direction').value,quota:Number(quota)/100,ratio:$('ratio').value,method:$('method').value,mode:$('mode').value});
 renderResults(latest);$('status').textContent='Completed: '+records.length.toLocaleString()+' model-query input records; '+latest.rows.length+' result rows from '+label+'. Core '+latest.version+'.';$('download-csv').disabled=$('download-json').disabled=false;
 }catch(e){if(token===serial){$('status').textContent=e.message;$('status').className='error';latest=null;}}
 finally{if(token===serial)$('run').disabled=false;}
}
$('run').onclick=run;
$('download-csv').onclick=()=>{if(latest)download('TDR_Bench_results.csv',resultCSV(latest));};
$('download-json').onclick=()=>{if(latest)download('TDR_Bench_results.json',JSON.stringify(latest,null,2),'application/json');};
renderGrid();choose();run();
