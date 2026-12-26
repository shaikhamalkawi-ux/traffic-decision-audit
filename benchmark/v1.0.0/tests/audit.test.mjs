import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {audit,auditWithSelection,parseCSV,METHODS,MODES} from '../tdr.mjs';
const load=name=>parseCSV(fs.readFileSync(new URL('../examples/'+name+'.csv',import.meta.url),'utf8'));
for(const [name,threshold,direction] of [['tank_low',10,'low'],['air_indicator_high',50,'high'],['uci_co_day_ahead',2,'high']]){
  const rows=load(name);
  test(name+' frozen result',()=>assert.deepEqual(audit(rows,{threshold,direction}),JSON.parse(fs.readFileSync(new URL('../expected/'+name+'.json',import.meta.url)))));
  test(name+' coverage, counting and cost 5 policies × 2 modes × 3 quotas × 2 ratios',()=>{
    for(const method of METHODS)for(const mode of MODES)for(const quota of [0,.9,1])for(const ratio of [1,5]){
      const a=audit(rows,{threshold,direction,method,mode,quota,ratio});
      for(const r of a.rows){
        assert(r.missed+r.false_alarms<=r.scored_issued);assert(r.scored_issued<=r.issued&&r.issued<=r.candidates);assert(r.scored_issued<=r.eligible);assert.equal(r.cost,ratio*r.missed+r.false_alarms);
        if(quota===0){assert.equal(r.issued,0);assert.equal(r.loss_1000_scored,null);}
        if(quota===1){assert.equal(r.issued,r.candidates);assert.equal(r.scored_issued,r.eligible);}
        if(mode==='daily_eligible')assert.equal(r.issued,r.scored_issued);
      }
    }
  });
  test(name+' issue-time selection invariant to future outcomes and eligibility',()=>{
    const changed=rows.map(r=>r.partition==='test'?{...r,eligible:'1',observed:String(threshold+100)}:r);
    for(const method of METHODS){
      const s={threshold,direction,method,mode:'issue_all'};
      const a=auditWithSelection(rows,s),b=auditWithSelection(changed,s);
      assert.deepEqual(a.rows.map(r=>r.selected_keys),b.rows.map(r=>r.selected_keys));
    }
  });
}
test('reject invalid and mismatched support, timestamps, duplicates, eligibility, nonfinite and malformed CSV',()=>{
  const a=load('tank_low'),s={threshold:10};
  assert.throws(()=>audit(a.slice(1),s),/Unequal model support/);
  assert.throws(()=>audit([...a,a[0]],s),/Duplicate key/);
  assert.throws(()=>audit(a.map(r=>r.partition==='test'?{...r,date:'2024-01-01'}:r),s),/Duplicate key|Chronological/);
  assert.throws(()=>audit(a.map((r,i)=>i===0?{...r,ref_1:'999'}:r),s),/Unequal key/);
  assert.throws(()=>audit(a.map((r,i)=>i===0?{...r,eligible:'maybe'}:r),s),/eligible/);
  assert.throws(()=>audit(a.map((r,i)=>i===0?{...r,forecast:'Infinity'}:r),s),/Invalid forecast/);
  assert.throws(()=>audit(a.map((r,i)=>i===0?{...r,date:'2025-02-30'}:r),s),/Date must be valid/);
  assert.throws(()=>parseCSV('a,b\n"abc,def'),/Unclosed CSV/);
});
test('inclusive threshold equality for high and low, and high reflection',()=>{
  const a=load('tank_low');const base=audit(a,{threshold:10,direction:'low'});
  const x=a.map(r=>({...r,forecast:String(-Number(r.forecast)),observed:r.observed===''?'':String(-Number(r.observed)),ref_1:String(-Number(r.ref_1)),ref_2:String(-Number(r.ref_2)),ref_3:String(-Number(r.ref_3))}));
  const b=audit(x,{threshold:-10,direction:'high'});
  assert.deepEqual(base.rows,b.rows);assert.deepEqual(base.reversals,b.reversals);
  const eq=a.map(r=>({...r,forecast:'10',observed:r.eligible==='1'?'10':''}));
  const c=audit(eq,{threshold:10,direction:'high',quota:1});
  for(const r of c.rows){assert.equal(r.missed,0);assert.equal(r.false_alarms,0);}
});
