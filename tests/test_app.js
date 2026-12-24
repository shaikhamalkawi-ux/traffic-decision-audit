const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const ctx={window:{}};vm.createContext(ctx);vm.runInContext(fs.readFileSync('docs/data.js','utf8'),ctx);
const {aggregate,decide,decideSigned}=require('../docs/audit.js'),d=ctx.window.AUDIT_DATA;
assert.equal(d.length,3456);
for (const [c,n,rel,wrong,sr,sw] of [[0,49823,4525,57,6354,132],[1,29187,18760,39,24368,441],[2,157320,120020,1014,126108,1816]]){
 const a=aggregate(d,c,3,'all',0.7,0.9); assert.equal(a.length,7);assert.equal(a[6].released,sr);assert.equal(a[6].wrong,sw);assert.equal(a[4].eligible,n);assert.equal(a[4].released,rel);assert.equal(a[4].wrong,wrong);
}
for(let c=0;c<3;c++)for(let m=0;m<4;m++)for(const h of ['all',15,30,60])for(const t of [.6,.7,.8])for(const q of [.5,.7,.8,.9,.95,1]){
 const a=aggregate(d,c,m,h,t,q);assert(a[5].released<=a[4].released&&a[4].released<=a[3].released&&a[3].released<=a[6].released);assert(a.every(x=>x.eligible===a[0].eligible&&x.wrong<=x.released&&x.released<=x.eligible));
}
assert.equal(decide(.65,.02,.1,.7).status,'HOLD');assert.equal(decide(.4,.01,.02,.7).status,'ALERT');assert.equal(decide(.9,.01,.02,.7).status,'CLEAR');assert.equal(decide(.7,0,0,.7).status,'HOLD');assert.equal(decide(.5,-1,0,.7).status,'INVALID');
assert.equal(decideSigned(.6,.15,.10,.7).status,'ALERT');assert.equal(decideSigned(.8,.35,.10,.7).status,'HOLD');assert.equal(decideSigned(.8,-.10,.10,.7).status,'CLEAR');assert.equal(decideSigned(.7,0,0,.7).status,'HOLD');
console.log('PASS: 3456 aggregate cells, all filters, primary paper counts, boundary decision tests');
