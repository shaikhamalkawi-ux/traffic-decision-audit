/* Execute the actual browser logic in Node with a minimal document shim;
 * checks data, filtering, rank calculation, rendering calls and CSV output.
 * A real browser smoke check is separate. */
const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert');
const a=path.join(__dirname,'../public/docs/r10.html');const root=fs.existsSync(a)?a:path.join(__dirname,'../../docs/r10.html');
const html=fs.readFileSync(root,'utf8');
class E {constructor(){this.children=[];this.value='';this.textContent='';this.attrs={};this.disabled=false}setAttribute(k,v){this.attrs[k]=v}appendChild(e){this.children.push(e);return e}replaceChildren(){this.children=[]}addEventListener(k,f){this[k]=f}click(){this.clicked=true}scrollIntoView(){this.scrolled=true}}
const elements=Object.fromEntries(['source','horizon','mode','method','ratio','quota','status','maewin','losswin','reversal','eligible','rows','chart','download','explore-aarhus','evaluation-settings'].map(k=>[k,new E()]));
Object.assign(elements.source,{value:'uk'});Object.assign(elements.horizon,{value:'60'});Object.assign(elements.mode,{value:'daily_eligible'});Object.assign(elements.method,{value:'Minimax'});Object.assign(elements.ratio,{value:'5'});Object.assign(elements.quota,{value:'.9'});
const doc={getElementById:k=>elements[k],createElement:()=>new E(),createElementNS:()=>new E()};
const context=vm.createContext({window:{},document:doc,Blob,Response,DecompressionStream,Uint8Array,atob,URL,setTimeout,console});
for(const s of ['uk','pems08','aarhus'])vm.runInContext(fs.readFileSync(path.join(path.dirname(root),'r10_data',s+'.js'),'utf8'),context);
const code=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
vm.runInContext(code,context);
(async()=>{
 await vm.runInContext('update()',context);
 assert.equal(elements.rows.children.length,9);assert.equal(elements.reversal.textContent,'9 / 33');
 let n=await vm.runInContext(`(async()=>{let n=0;for(const s of ['uk','pems08','aarhus']){let rr=await data(s);if(rr.length!==5400)throw Error('rows');let cells=new Map();for(const r of rr){let k=r.slice(1,6).join('|');cells.set(k,(cells.get(k)||[]).concat([r]))}for(const rs of cells.values()){if(rs.length!==9)throw Error('models');let x=metrics(rs);for(const v of x){if(v.cost!==v.ratio*v.fc+v.fa||v.scored_issued>v.issued)throw Error('accounting')}const t=rank(x);if(t.reversals>t.pairs)throw Error('rank');n++}}return n})()`,context)
 assert.equal(n,1800);elements.mode.value='issue_all';elements.ratio.value='10';elements.quota.value='.5';elements['explore-aarhus'].click();await vm.runInContext('update()',context);assert.equal(elements.source.value,'aarhus');assert.equal(elements.horizon.value,'60');assert.equal(elements.mode.value,'daily_eligible');assert.equal(elements.ratio.value,'5');assert.equal(elements.quota.value,'.9');assert.equal(elements['evaluation-settings'].scrolled,true);assert.equal(elements.reversal.textContent,'20 / 36');assert.equal(elements.eligible.textContent,'2,281');assert(elements.rows.children.some(r=>r.children.some(c=>c.textContent==='655.41')));assert(elements.rows.children.some(r=>r.children.some(c=>c.textContent==='566.86')));
 elements.mode.value='issue_all';await vm.runInContext('update()',context);assert.equal(elements.reversal.textContent,'22 / 36');assert.equal(elements.rows.children.length,9);elements.download.onclick();
 console.log('PASS: actual app JS; 1800 cells / 16200 rows, filter and render calls, Aarhus worked-example preset, download handler; no real-browser claim');
})().catch(e=>{console.error(e);process.exit(1)})

