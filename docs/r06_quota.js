function quotaSelect(data,source,model,horizon,mode,target,methods){
 const rows=data.filter(r=>r[0]===source&&r[1]===model&&(horizon==="all"||r[2]===+horizon)&&r[3]===mode&&r[4]===+target&&methods.includes(r[5]));
 const map=new Map(); for(const r of rows){const a=map.get(r[5])||Array(7).fill(0);for(let j=0;j<7;j++)a[j]+=r[j+6];map.set(r[5],a)}
 return [...new Set(methods)].filter(m=>map.has(m)).map(rule=>{const [eligible,released,held,wrong,clear,alert,cost]=map.get(rule);return {rule,eligible,released,held,wrong,clear,alert,cost,coverage:released/eligible,risk:released?wrong/released:null,miss:1000*clear/eligible,cost1000:1000*cost/eligible}});
}
if(typeof module!=="undefined")module.exports={quotaSelect};
if(typeof document!=="undefined"){
 const $=id=>document.getElementById(id),fmt=n=>n.toLocaleString("en-US"),pct=n=>n===null?"—":(100*n).toFixed(2)+"%";let result=[];
 const methods=["Cost minimax","Action-specific","Forecast margin","Direct empirical","Signed symmetric","Equal-tail joint"];
 $("qsource").innerHTML=[...new Set(QUOTA_DATA.map(r=>r[0]))].map(s=>'<option value="'+s+'">'+s.replaceAll("_"," ")+'</option>').join("");$("qsource").value="uk";["qone","qtwo"].forEach((id,i)=>{$(id).innerHTML=methods.map(m=>'<option>'+m+'</option>').join("");$(id).value=methods[i]});
 function render(){const s=$("qsource").value,m=$("qmodel").value,h=$("qhorizon").value,mode=$("qmode").value,t=$("qtarget").value;result=quotaSelect(QUOTA_DATA,s,m,h,mode,t,[$("qone").value,$("qtwo").value]);
 $("qrows").innerHTML=result.map(r=>'<tr><td>'+r.rule+'</td><td>'+fmt(r.eligible)+'</td><td>'+fmt(r.released)+'</td><td>'+fmt(r.held)+'</td><td>'+fmt(r.wrong)+'</td><td>'+fmt(r.clear)+'</td><td>'+fmt(r.alert)+'</td><td>'+pct(r.coverage)+'</td><td>'+pct(r.risk)+'</td><td>'+r.miss.toFixed(2)+'</td><td>'+r.cost1000.toFixed(2)+'</td></tr>').join("");$("qnote").textContent=mode==="matched_day"?"Equal release counts within each day, horizon and seed are retrospective comparisons, not prospective policies.":"Only calibration scores set the cutoff; actual test coverage may differ from the target.";
 }
 ["qsource","qmodel","qhorizon","qmode","qtarget","qone","qtwo"].forEach(id=>$(id).addEventListener("change",render));render();
}
