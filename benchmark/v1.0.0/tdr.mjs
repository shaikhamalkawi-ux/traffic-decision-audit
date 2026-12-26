/** TDR-Bench 1.0.0 — model-agnostic threshold decision audit, CC0-1.0. */
export const VERSION="1.0.0";
export const METHODS=["Margin","Minimax","Union","EmpiricalRisk","ForecastInterval"];
export const MODES=["daily_eligible","issue_all"];
const EPS=1e-12;
const REQUIRED=["model","partition","date","batch","item","horizon","eligible","forecast","observed","ref_1","ref_2","ref_3"];
const cmp=(a,b)=>a<b?-1:a>b?1:0;
function assert(b,m){if(!b)throw new Error(m);}
export function parseCSV(text){
  const rows=[];let row=[],field="",quoted=false,closed=false;
  text=String(text).replace(/^\uFEFF/,"");
  for(let i=0;i<text.length;i++){
    let c=text[i];
    if(quoted){if(c==='"'){if(text[i+1]==='"'){field+='"';i++;}else{quoted=false;closed=true;}}else field+=c;continue;}
    if(c===','){row.push(field);field="";closed=false;}
    else if(c==='\n'||c==='\r'){if(c==='\r'&&text[i+1]==='\n')i++;row.push(field);if(row.some(x=>x!==""))rows.push(row);row=[];field="";closed=false;}
    else if(c==='"'&&field===""&&!closed)quoted=true;
    else{assert(c!=='"'&&!closed,"Malformed CSV field");field+=c;}
  }
  assert(!quoted,"Unclosed CSV quote");
  row.push(field);if(row.some(x=>x!==""))rows.push(row);
  assert(rows.length>=2,"CSV has no data");
  const head=rows.shift().map(x=>x.trim());
  assert(new Set(head).size===head.length,"Duplicate CSV headers");
  for(const c of REQUIRED)assert(head.includes(c),"Missing column: "+c);
  return rows.map((r,i)=>{assert(r.length===head.length,"CSV column count at row "+(i+2));return Object.fromEntries(head.map((h,j)=>[h,r[j]]));});
}
function num(v,label){assert(v!==undefined&&String(v).trim()!=="","Missing "+label);const n=Number(v);assert(Number.isFinite(n),"Invalid "+label);return n;}
function normalize(records){
  const modelMap=new Map();
  for(const [i,x] of records.entries()){
    const r={};for(const c of ["model","partition","date","batch","item","horizon"]){r[c]=String(x[c]??"").trim();assert(r[c]!==""&& !/[\u0000-\u001f]/.test(r[c]),"Invalid "+c+" at row "+(i+2));}
    assert(["calibration","test"].includes(r.partition),"Invalid partition");
    assert(/^\d{4}-\d{2}-\d{2}$/.test(r.date)&&!isNaN(Date.parse(r.date))&&new Date(r.date+"T00:00:00Z").toISOString().slice(0,10)===r.date,"Date must be valid YYYY-MM-DD");
    const e=String(x.eligible).toLowerCase().trim();assert(["true","false","1","0"].includes(e),"eligible must be true/false or 1/0");r.eligible=e==="true"||e==="1";
    r.forecast=num(x.forecast,"forecast");
    r.observed=String(x.observed??"").trim()===""?null:num(x.observed,"observed");assert(!r.eligible||r.observed!==null,"Eligible row requires observed");
    r.refs=[1,2,3].map(j=>num(x["ref_"+j],"ref_"+j));
    r.key=JSON.stringify([r.partition,r.date,r.batch,r.item,r.horizon]);
    if(!modelMap.has(r.model))modelMap.set(r.model,new Map());
    const m=modelMap.get(r.model);assert(!m.has(r.key),"Duplicate key for "+r.model+": "+r.key);m.set(r.key,r);
  }
  assert(modelMap.size>=1,"No models");
  const models=[...modelMap.keys()].sort(cmp), base=modelMap.get(models[0]);
  for(const model of models){
    const m=modelMap.get(model);assert(m.size===base.size,"Unequal model support: "+model);
    for(const [k,a] of base){const b=m.get(k);assert(b&&a.eligible===b.eligible&&a.observed===b.observed&&a.refs.every((v,j)=>v===b.refs[j]),"Unequal key/reference/observation/eligibility: "+model+" "+k);}
  }
  const sorted=new Map(models.map(m=>[m,[...modelMap.get(m).values()].sort((a,b)=>cmp(a.key,b.key))]));
  const horizons=[...new Set([...base.values()].map(r=>r.horizon))].sort(cmp);
  for(const h of horizons){
    const rows=[...base.values()].filter(r=>r.horizon===h),c=rows.filter(r=>r.partition==="calibration"),t=rows.filter(r=>r.partition==="test");
    assert(c.some(r=>r.eligible)&&t.some(r=>r.eligible),"Horizon "+h+" requires eligible calibration and test");
    const firstTest=t.reduce((lo,v)=>v.date<lo?v.date:lo,t[0].date);
    assert(c.every(r=>r.date<firstTest),"Chronological split violated in "+h);
  }
  return {sorted,models,horizons};
}
const quant=(a,p,method="higher")=>{a=[...a].sort((x,y)=>x-y);assert(a.length>0,"Empty quantile");let k=(a.length-1)*p,l=Math.floor(k),u=Math.ceil(k);return method==="higher"?a[u]:a[l]+(a[u]-a[l])*(k-l);};
const sq=x=>x*x;
function calibration(c,t,tau){
  const cm=c.map(r=>Math.abs(r.forecast-tau)),ca=c.map(r=>r.forecast<=tau),cw=c.map((r,i)=>ca[i] !== (r.observed<=tau));
  const bounds=[0,1,2].map(j=>{const d=c.map(r=>r.observed-r.refs[j]);return [Math.max(0,quant(d.map(v=>-v),.9)),Math.max(0,quant(d,.9))];});
  const rad=quant(c.map(r=>Math.abs(r.forecast-r.observed)),.9);
  const bins=[true,false].map(label=>{const all=c.map((_,i)=>i).filter(i=>ca[i]===label),pool=all.length?all:c.map((_,i)=>i);
    const edges=all.length?[...new Set([.2,.4,.6,.8].map(p=>quant(cm.filter((_,i)=>ca[i]===label),p,"linear")))]:[];
    const bin=m=>edges.filter(v=>v<=m).length;
    return {bin,prob: Array.from({length:edges.length+1},(_,b)=>{let a=all.filter(i=>bin(cm[i])===b);if(a.length<30)a=pool;return (1+a.filter(i=>cw[i]).length)/(a.length+2);})};});
  return t.map(r=>{const alert=r.forecast<=tau,margin=Math.abs(r.forecast-tau),L=r.refs.map((v,j)=>v-bounds[j][0]),U=r.refs.map((v,j)=>v+bounds[j][1]),b=bins[alert?0:1];
    return {...r,alert,margin,ss:alert?tau-U[0]:L[0]-tau,su:alert?tau-Math.max(...U):Math.min(...L)-tau,prob:b.prob[b.bin(margin)],sf:margin-rad};});
}
function evaluate(records,{threshold,direction="low",quota=.9,ratio=5,method="Minimax",mode="daily_eligible"}={}){
  const tau=num(threshold,"threshold"); quota=num(quota,"quota"); ratio=num(ratio,"ratio");
  assert(quota>=0&&quota<=1&&ratio>0,"Quota must be 0–1; ratio > 0");
  assert(["low","high"].includes(direction)&&METHODS.includes(method)&&MODES.includes(mode),"Unknown setting");
  const {sorted,models,horizons}=normalize(records);const s=direction==="low"?1:-1,T=s*tau,rows=[];
  for(const model of models)for(const horizon of horizons){
    let a=sorted.get(model).filter(r=>r.horizon===horizon).map(r=>({...r,forecast:s*r.forecast,observed:r.observed===null?null:s*r.observed,refs:r.refs.map(v=>s*v)}));
    const c=a.filter(r=>r.partition==="calibration"&&r.eligible),raw=a.filter(r=>r.partition==="test"),t=calibration(c,raw,T),groups=new Map();
    let N=0,AE=0,SE=0;for(const r of t){if(r.eligible){N++;AE+=Math.abs(r.forecast-r.observed);SE+=sq(r.forecast-r.observed);}
      if(mode==="daily_eligible"&&!r.eligible)continue;const k=mode==="daily_eligible"?r.date:JSON.stringify([r.date,r.batch]);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r);}
    const rank=r=>{const max=r.alert?1:ratio;let cost=0,slack=r.margin;
      if(method==="EmpiricalRisk")cost=r.prob*max;
      else if(method!=="Margin"){slack=method==="Minimax"?r.ss:method==="Union"?r.su:r.sf;cost=slack>EPS?0:max;}return {r,cost,slack};};
    let candidates=0,issued=0,scored_issued=0,missed=0,false_alarms=0;
    const selected_keys=[];
    for(const g of groups.values()){candidates+=g.length;const k=Math.floor(quota*g.length);
      const order=g.map(rank).sort((a,b)=>a.cost-b.cost||b.slack-a.slack||cmp(a.r.key,b.r.key));
      for(const {r} of order.slice(0,k)){issued++;selected_keys.push(r.key);if(r.eligible){scored_issued++;if(!r.alert&&r.observed<=T)missed++;if(r.alert&&r.observed>T)false_alarms++;}}}
    const cost=ratio*missed+false_alarms;
    rows.push({model,horizon,calibration:c.length,candidates,eligible:N,issued,scored_issued,missed,false_alarms,cost,MAE:AE/N,RMSE:Math.sqrt(SE/N),issued_fraction:candidates?issued/candidates:null,scored_fraction:scored_issued/N,loss_1000:1000*cost/N,loss_1000_scored:scored_issued?1000*cost/scored_issued:null,selected_keys});
  }
  const reversals=horizons.map(h=>{const g=rows.filter(r=>r.horizon===h);let pairs=0,ties=0,reversals=0;for(let i=0;i<g.length;i++)for(let j=i+1;j<g.length;j++){pairs++;const p=g[i].MAE-g[j].MAE,l=g[i].loss_1000-g[j].loss_1000;if(Math.abs(p)<=EPS||Math.abs(l)<=EPS)ties++;else if(p*l<0)reversals++;}
    return {horizon:h,models:g.length,pairs,ties,reversals,reversal_fraction:pairs===ties?null:reversals/(pairs-ties)};});
  return {version:VERSION,settings:{threshold:tau,direction,quota,ratio,method,mode},rows,reversals};
}
export function audit(records,settings){const a=evaluate(records,settings);return {...a,rows:a.rows.map(({selected_keys,...r})=>r)};}
export function auditWithSelection(records,settings){return evaluate(records,settings);}
