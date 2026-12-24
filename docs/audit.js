"use strict";
const CITY=["Shenzhen","Los-loop (T-GCN)","PeMSD7(M) (STGCN)","PEMS-BAY (DCRNN)"];
const MODEL=["Persistence","Diurnal","Graph reference","Local neural"];
const METHOD=["Always","Residual only","Direct empirical","Exact difference + budget","Local + budget","Global + budget","Signed reference + budget","Action-specific one-sided","Equal-tail joint"];
const fmt=n=>n.toLocaleString("en-US");
const pct=n=>n===null?"—":(100*n).toFixed(2)+"%";
function aggregate(data,city,model,horizon,threshold,q){return METHOD.map((name,i)=>{
 const rows=data.filter(r=>r[0]===city&&r[1]===model&&(horizon==="all"||r[2]===Number(horizon))&&r[3]===i&&r[4]===(i<2?0:q)&&r[5]===threshold);
 const [eligible,released,wrong,falseClear,falseAlert]=rows.reduce((a,r)=>[a[0]+r[6],a[1]+r[7],a[2]+r[8],a[3]+r[9],a[4]+r[10]],[0,0,0,0,0]);
 return {name,eligible,released,wrong,falseClear,falseAlert,coverage:eligible?released/eligible:null,risk:released?wrong/released:null};
})}
function decide(p,b,m,t){if(![p,b,m,t].every(Number.isFinite)||b<0||m<0)return {status:"INVALID",lo:NaN,hi:NaN};const r=b+m+1e-10,lo=p-r,hi=p+r;return {status:hi<=t?"ALERT":lo>t?"CLEAR":"HOLD",lo,hi};}
function decideSigned(p,d,m,t){if(![p,d,m,t].every(Number.isFinite)||m<0)return {status:"INVALID",lo:NaN,hi:NaN};const r=p-d,lo=r-m-1e-10,hi=r+m+1e-10;return {status:p<=t&&hi<=t?"ALERT":p>t&&lo>t?"CLEAR":"HOLD",lo,hi};}
function decideDirectional(p,d,l,u,t){if(![p,d,l,u,t].every(Number.isFinite)||l<0||u<0)return {status:"INVALID",endpoint:NaN,direction:"invalid"};const r=p-d,alert=p<=t,endpoint=alert?r+u+1e-10:r-l-1e-10;return {status:alert&&endpoint<=t?"ALERT":!alert&&endpoint>t?"CLEAR":"HOLD",endpoint,direction:alert?"upper":"lower"};}
if(typeof module!=="undefined")module.exports={aggregate,decide,decideSigned,decideDirectional};
if(typeof document!=="undefined"){
 const el=id=>document.getElementById(id);
 const ids=["city","model","horizon","threshold","quantile"];
 let selected=[];
 function render(){const [c,m,h,t,q]=ids.map(id=>el(id).value); selected=aggregate(window.AUDIT_DATA,+c,+m,h,+t,+q);
  const l=selected[7];el("eligible").textContent=fmt(l.eligible);el("released").textContent=fmt(l.released);el("risk").textContent=pct(l.risk);el("coverage").textContent=pct(l.coverage);
  el("results").innerHTML=selected.map((r,i)=>`<tr class="${i===7?"local":""}"><td>${r.name}</td><td>${fmt(r.released)}</td><td>${fmt(r.wrong)}</td><td>${fmt(r.falseClear)}</td><td>${fmt(r.falseAlert)}</td><td>${pct(r.coverage)}</td><td>${pct(r.risk)}</td></tr>`).join("");
  el("bars").innerHTML=selected.map(r=>`<div class="bar-row"><span class="name">${r.name}</span><div class="bar-track"><div class="bar-fill teal" style="width:${100*(r.coverage??0)}%"></div></div><span class="bar-val">${pct(r.coverage)}</span><div class="bar-track"><div class="bar-fill orange" style="width:${100*(r.risk??0)}%"></div></div><span class="bar-val">${pct(r.risk)}</span></div>`).join("");}
 ids.forEach(id=>el(id).addEventListener("change",render));render();
 el("download").addEventListener("click",()=>{const [c,m,h,t,q]=ids.map(id=>el(id).value); const rows=[["city","model","horizon","threshold","empirical_quantile","method","eligible","released","wrong","wrong_clear","wrong_alert","coverage","risk"],...selected.map((r,i)=>[CITY[+c],MODEL[+m],h,t,i<2?"not applicable":q,r.name,r.eligible,r.released,r.wrong,r.falseClear,r.falseAlert,r.coverage??"",r.risk??""])];const blob=new Blob([rows.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\n")],{type:"text/csv"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="traffic-audit-selection.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});
 const ci=["pred","bound","budget","tau"],co=["pOut","bOut","mOut","tOut"];
 function calc(){const v=ci.map(id=>+el(id).value);v.forEach((n,i)=>el(co[i]).textContent=n.toFixed(2));const d=decide(...v);el("decision").textContent=d.status;el("decision").className="decision "+d.status.toLowerCase();el("intervalText").textContent="Forecast interval ["+d.lo.toFixed(3)+", "+d.hi.toFixed(3)+"]";const pos=n=>100*(n+1)/3.5;el("band").style.left=pos(d.lo)+"%";el("band").style.width=(pos(d.hi)-pos(d.lo))+"%";el("marker").style.left=pos(v[3])+"%";el("dot").style.left=pos(v[0])+"%";el("reason").textContent=d.status==="HOLD"?"The interval crosses the low-speed threshold. Abstain from issuing a binary decision.":d.status==="ALERT"?"The upper endpoint is at or below the threshold. Release a low-speed alert, conditional on the budget.":"The lower endpoint is strictly above the threshold. Release a clear decision, conditional on the budget.";}
 function signedCalc(){const p=+el("pred").value,b=+el("bound").value,m=+el("budget").value,t=+el("tau").value;
 const sl=el("signed"); const d=Math.max(-b,Math.min(b,+sl.value));sl.min=-b;sl.max=b;sl.value=d;el("dOut").textContent=d.toFixed(2);
 const s=decideSigned(p,d,m,t);el("signedDecision").textContent=s.status;el("signedDecision").className="decision "+s.status.toLowerCase();el("signedInterval").textContent="Reference interval ["+s.lo.toFixed(3)+", "+s.hi.toFixed(3)+"]";
 el("signedReason").textContent=s.status==="HOLD"?"The reference interval does not fully support the original forecast label.": "The entire reference interval supports the original forecast label, conditional on the discrepancy budget.";
 }
 function directionalCalc(){const p=+el("pred").value,d=+el("signed").value,l=+el("loBudget").value,u=+el("upBudget").value,t=+el("tau").value; el("loOut").textContent=l.toFixed(2);el("upOut").textContent=u.toFixed(2);const x=decideDirectional(p,d,l,u,t);el("directionDecision").textContent=x.status;el("directionDecision").className="decision "+x.status.toLowerCase();el("directionCondition").textContent="Relevant "+x.direction+" endpoint: "+x.endpoint.toFixed(3);el("directionReason").textContent=x.status==="HOLD"?"The relevant one-sided endpoint does not support the original forecast label.":"Release is conditionally valid only if the relevant realized discrepancy is inside its declared one-sided bound.";} ci.forEach(id=>el(id).addEventListener("input",()=>{calc();signedCalc();directionalCalc()}));el("signed").addEventListener("input",()=>{signedCalc();directionalCalc()});["loBudget","upBudget"].forEach(id=>el(id).addEventListener("input",directionalCalc));calc();signedCalc();directionalCalc();
}
