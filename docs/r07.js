(function(root){
"use strict";
function records(cols,rows){return rows.map(row=>Object.fromEntries(cols.map((c,i)=>[c,row[i]])));}
function stats(a){if(!a)return null;return {...a,coverage:a.eligible?a.released/a.eligible:null,risk:a.released?a.wrong/a.released:null,miss:a.eligible?1000*a.falseClear/a.eligible:null,weighted:a.eligible?1000*a.cost/a.eligible:null};}
function lookup(rows,filter){return stats(rows.find(r=>Object.entries(filter).every(([k,v])=>r[k]===v)));}
function summarize(a,b){if(!a||!b)return null;return {sameEligible:a.eligible===b.eligible,sameReleased:a.released===b.released,deltaFC:b.falseClear-a.falseClear,deltaWrong:b.wrong-a.wrong,deltaCost:b.cost-a.cost};}
const api={records,stats,lookup,summarize};if(typeof module!=="undefined")module.exports=api;root.R07Api=api;
if(typeof document==="undefined")return;
const data=R07_DATA,main=records(data.columns,data.rows),ev=records(data.eventColumns,data.eventRows),vol=records(data.volumeColumns,data.volumeRows);
const e=id=>document.getElementById(id), val=id=>e(id).value;
const fields=['view','source','partition','model','horizon','predGraph','refGraph','mode','target','stratum','methodA','methodB'];
const defaults={view:'primary',source:'nyc',partition:'fresh_test',model:'MLP',horizon:'60',predGraph:'distance',refGraph:'distance',mode:'matched',target:'0.9',stratum:'near',methodA:'Directional',methodB:'Minimax'};
const labels={nyc:'New York',chicago:'Chicago',fresh_test:'May–Aug 2024 holdout',early_test:'Chronological test',distance:'Proximity graph',isolated:'Node-local',matched:'Exact daily quota (retrospective)',calibrated:'Calibration-only fixed threshold',primary:'Traffic audit',event:'NYC crash proximity',volume:'UK observed volume',near:'Within 100 m / ±60 min',not_near:'Not near',d50:'Within 50 m',d200:'Within 200 m',t30:'±30 min',t120:'±120 min',control7d:'Time-shift control (+7 days)',matched_event:'Matched event-near target',matched_non_event:'Matched non-event target',low:'At/below training median',high:'Above training median',missing:'Missing volume'};
function opts(id,values,desired){const x=e(id),old=desired??x.value;x.replaceChildren();values.forEach(v=>{let o=document.createElement('option');o.value=v;o.textContent=labels[v]??String(v);x.append(o)});if(values.map(String).includes(String(old)))x.value=old;}
const u=(rows,k)=>[...new Set(rows.map(r=>r[k]))];
const by=(r,k)=>r.filter(x=>x[k]===val(k) || (typeof x[k]==='number'&&x[k]===Number(val(k))));
function visible(id,show){e('field-'+id).hidden=!show;}
function controls(first=false){
 opts('view',['primary','event','volume'],first?defaults.view:undefined);let view=val('view'),primary=view==='primary',evview=view==='event';
 let r=primary?main:evview?ev:vol;
 visible('source',primary);visible('partition',view!=='volume');visible('predGraph',primary);visible('refGraph',primary);visible('mode',primary);visible('target',primary);visible('stratum',!primary);
 if(primary){opts('source',u(r,'source'),first?defaults.source:undefined);r=by(r,'source');}
 if(view!=='volume'){opts('partition',u(r,'partition'),first?defaults.partition:undefined);r=by(r,'partition');}
 opts('model',u(r,'model'),first?defaults.model:undefined);r=by(r,'model');
 opts('horizon',u(r,'horizon').sort((a,b)=>a-b),first?defaults.horizon:undefined);r=by(r,'horizon');
 if(primary){for(const k of ['predGraph','refGraph','mode','target']){opts(k,u(r,k),first?defaults[k]:undefined);r=by(r,k);}}
 else{opts('stratum',u(r,'stratum'),first?defaults.stratum:undefined);r=by(r,'stratum');}
 const methods=u(r,'method');opts('methodA',methods,first?defaults.methodA:undefined);opts('methodB',methods,first?defaults.methodB:undefined);return r;
}
const fmt=x=>x==null?'—':Number(x).toLocaleString('en-US',{maximumFractionDigits:2});
const percent=x=>x==null?'—':fmt(100*x)+'%';
function render(first=false){
 const r=controls(first),A=stats(r.find(x=>x.method===val('methodA'))),B=stats(r.find(x=>x.method===val('methodB')));
 const metrics=[['Eligible','eligible'],['Released','released'],['Held','held'],['Wrong releases','wrong'],['False CLEAR','falseClear'],['False ALERT','falseAlert'],['Observed coverage','coverage'],['Wrong / released','risk'],['False CLEAR / 1,000 eligible','miss'],['Weighted illustrated loss / 1,000','weighted']];
 const tbody=e('results');tbody.replaceChildren();
 for(const [name,k] of metrics){let tr=document.createElement('tr');for(const t of [name,['coverage','risk'].includes(k)?percent(A?.[k]):fmt(A?.[k]),['coverage','risk'].includes(k)?percent(B?.[k]):fmt(B?.[k])]){let td=document.createElement('td');td.textContent=t;tr.append(td)}tbody.append(tr);}
 e('headingA').textContent=val('methodA');e('headingB').textContent=val('methodB');const s=summarize(A,B);e('summary').textContent=!s?'No available result.':(s.sameReleased?'Same release count. ':'Different actual release counts. ')+'Method B minus A: '+fmt(s.deltaFC)+' false CLEAR; '+fmt(s.deltaWrong)+' total wrong; '+fmt(s.deltaCost)+' illustrative weighted loss.';
 e('consistency').textContent=val('view')==='primary'?'Thresholds are fitted only on earlier calibration observations; exact daily release uses retrospectively eligible queries.':val('view')==='event'?'Retrospective crash proximity; not a congestion diagnosis. Matching is within evaluation partitions. Quotas were set globally, not per stratum.':'Retrospective volume strata from R06 WebTRIS query archive; no forecast refit.';
 const bar=e('bars');bar.replaceChildren();for(const [tag,a] of [[val('methodA'),A],[val('methodB'),B]]){const div=document.createElement('div');div.className='barrow';let l=document.createElement('strong');l.textContent=tag;let b=document.createElement('div');b.className='bartrack';let v=document.createElement('span');v.style.width=(a?.risk??0)*100+'%';v.className='barfill';b.append(v);let n=document.createElement('output');n.textContent=percent(a?.risk);div.append(l,b,n);bar.append(div);}
}
for(const k of fields)e(k).addEventListener('change',()=>render(false));render(true);
})(typeof window!=="undefined"?window:globalThis);
