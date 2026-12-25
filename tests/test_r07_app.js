const assert=require('node:assert/strict');const d=require('../docs/r07_data.js'),a=require('../docs/r07.js');
const rows=a.records(d.columns,d.rows);for(const r of rows){assert.equal(r.released+r.held,r.eligible);assert.equal(r.wrong,r.falseClear+r.falseAlert);assert.equal(r.cost,5*r.falseClear+r.falseAlert);}
const key={source:'nyc',partition:'fresh_test',model:'MLP',predGraph:'distance',refGraph:'distance',horizon:60,mode:'matched',target:.9};
const x=a.lookup(rows,{...key,method:'Directional'}),y=a.lookup(rows,{...key,method:'Minimax'});
assert.equal(x.eligible,54600);assert.equal(x.released,48815);assert.equal(x.falseClear,7913);assert.equal(y.falseClear,7490);assert.equal(y.wrong,12439);assert.equal(a.summarize(x,y).deltaFC,-423);
assert.equal(a.stats({eligible:0,released:0,wrong:0,falseClear:0,cost:0}).risk,null);assert.equal(a.lookup(rows,{source:'absent'}),null);
for(const r of a.records(d.eventColumns,d.eventRows)){assert.equal(r.wrong,r.falseClear+r.falseAlert);assert.equal(r.eligible,r.released+r.held);}
for(const r of a.records(d.volumeColumns,d.volumeRows)){assert.equal(r.wrong,r.falseClear+r.falseAlert);}
console.log('R07 app data checks passed:',rows.length,d.eventRows.length,d.volumeRows.length);
