const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const ctx={window:{}};vm.createContext(ctx);vm.runInContext(fs.readFileSync('docs/data.js','utf8'),ctx);
const {aggregate,decide,decideSigned,decideDirectional}=require('../docs/audit.js'),d=ctx.window.AUDIT_DATA;
assert.equal(d.length,6336);assert(d.every(r=>r[9]+r[10]===r[8]&&r[8]<=r[7]&&r[7]<=r[6]));
for (const [c,n,rel,wrong,sr,sw] of [[0,49823,29665,1172,6354,132],[1,29187,25533,659,24368,441],[2,157320,136203,3103,126108,1816],[3,280800,267565,3657,259848,2580]]){
 const a=aggregate(d,c,3,'all',0.7,0.9);assert.equal(a.length,9);assert.equal(a[7].eligible,n);assert.equal(a[7].released,rel);assert.equal(a[7].wrong,wrong);assert.equal(a[6].released,sr);assert.equal(a[6].wrong,sw);
}
let filters=0;
for(let c=0;c<4;c++)for(let m=0;m<4;m++)for(const h of ['all',15,30,60])for(const t of [.6,.7,.8])for(const q of [.5,.7,.8,.9,.95,1]){
 const a=aggregate(d,c,m,h,t,q);filters++; assert(a[5].released<=a[4].released&&a[4].released<=a[3].released&&a[3].released<=a[6].released&&a[6].released<=a[7].released&&a[8].released<=a[7].released);assert(a.every(x=>x.eligible===a[0].eligible&&x.wrong===x.falseClear+x.falseAlert&&x.wrong<=x.released&&x.released<=x.eligible));
}
assert.equal(decide(.65,.02,.1,.7).status,'HOLD');assert.equal(decideSigned(.6,.15,.10,.7).status,'ALERT');
assert.equal(decideDirectional(.6,0,.10,.04,.7).status,'ALERT');assert.equal(decideDirectional(.8,0,.04,.10,.7).status,'CLEAR');assert.equal(decideDirectional(.7,0,0,0,.7).status,'HOLD');assert.equal(decideDirectional(.6,0,-1,.1,.7).status,'INVALID');
console.log('PASS: 6336 aggregate cells, '+filters+' filters, R04/R05 paper counts, directional boundary checks');
