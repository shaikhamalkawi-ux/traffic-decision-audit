function selectR06(data,source,model,seed,horizon,mode){
 const rows=data[mode].filter(r=>r[0]===source&&r[1]===model&&(seed==="all"||r[2]===+seed)&&(horizon==="all"||r[3]===+horizon));
 const groups=new Map(); for(const r of rows){const a=groups.get(r[4])||[0,0,0,0,0,0,0];for(let i=0;i<7;i++)a[i]+=r[i+5];groups.set(r[4],a)}
 const order=mode==="native"?["Always","Signed symmetric","Action-specific","Rolling directional","Daily-block maximum"]:["Forecast margin","Signed symmetric","Action-specific","Rolling directional"];
 return order.filter(k=>groups.has(k)).map(k=>{const [eligible,released,wrong,clear,alert,conditional,cwrong]=groups.get(k);return {rule:k,eligible,released,wrong,clear,alert,conditional,cwrong,coverage:eligible?released/eligible:null,risk:released?wrong/released:null}});
}
if(typeof module!=="undefined")module.exports={selectR06};
if(typeof document!=="undefined"){
 const $=id=>document.getElementById(id),fmt=n=>n.toLocaleString("en-US"),pct=n=>n===null?"—":(n*100).toFixed(2)+"%";let selected=[];
 function render(){
 const source=$("source").value,model=$("model").value,horizon=$("horizon").value,mode=$("mode").value,learned=["MLP","Histogram GBDT"].includes(model);$("seed").disabled=!learned;const seed=learned?$("seed").value:"0";
 selected=selectR06(R06_DATA,source,model,seed,horizon,mode);
 $("rows").innerHTML=selected.map(r=>'<tr><td>'+r.rule+'</td><td>'+fmt(r.eligible)+'</td><td>'+fmt(r.released)+'</td><td>'+fmt(r.wrong)+'</td><td>'+fmt(r.clear)+'</td><td>'+fmt(r.alert)+'</td><td>'+pct(r.coverage)+'</td><td>'+pct(r.risk)+'</td></tr>').join("");
 $("note").textContent=mode==="matched"?"Each method releases the same number of records within model, seed, horizon and day, ranked without observed truth. The matched count is retrospective.":"Native rules can cover different fractions; more releases alone do not establish a risk improvement.";
 const b=R06_DATA.blocks.filter(r=>r.source===source&&(horizon==="all"||+r.horizon===+horizon));const k=b.filter(r=>r.block_covered==="True").length;$("blockstats").textContent=k+" of "+b.length+" held-out day-horizon blocks satisfied their realized rolling block bound. No independence assumption is made in this empirical count.";
 }
 ["source","model","seed","horizon","mode"].forEach(id=>$(id).addEventListener("change",render));render();
 $("export").addEventListener("click",()=>{const keys=["rule","eligible","released","wrong","clear","alert","conditional","cwrong","coverage","risk"];const s=[keys.join(","),...selected.map(r=>keys.map(k=>r[k]??"").join(","))].join("\n");const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([s],{type:"text/csv"}));a.download="R06-audit.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});
}
