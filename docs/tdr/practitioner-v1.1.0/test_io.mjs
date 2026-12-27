import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {createRequire} from 'node:module';
import path from 'node:path';
import {audit,METHODS,MODES} from '../v1.0.0/tdr.mjs';
import {SIMPLE,FULL,DEMO,csvMatrix,csvEncode,toRecords,xlsxMatrix,readInput,resultCSV} from './io.mjs';
const require=createRequire(import.meta.url);
let xml;try{xml=require('xml-js')}catch{xml=require(path.join(process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES||'', 'xml-js'))}
function wrap(n){return {getAttribute:k=>n.attributes?.[k]??null,getAttributeNS:(uri,k)=>n.attributes?.['r:'+k]??null,get textContent(){return (n.elements??[]).map(c=>c.type==='text'||c.type==='cdata'?c.text??c.cdata:wrap(c).textContent).join('')},getElementsByTagNameNS:(_ns,tag)=>{const out=[];const walk=v=>{for(const c of v.elements??[]){if(c.type==='element'){if(c.name.split(':').pop()===tag)out.push(wrap(c));walk(c);}}};walk(n);return out;}}}
const parseXml=s=>wrap(xml.xml2js(s,{compact:false}));
const template=await fs.readFile(new URL('./forecast_template.xlsx',import.meta.url));
const csv=await fs.readFile(new URL('./forecast_template.csv',import.meta.url),'utf8');
const file=(name,bytes)=>({name,size:bytes.length,arrayBuffer:async()=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),text:async()=>bytes.toString('utf8')});
const settings={threshold:10,ratio:5,quota:.9};
test('XLSX template matches direct editable table and CSV exactly',async()=>{
 const x=await readInput(file('data.xlsx',template),{parseXml}),c=await readInput(file('data.csv',Buffer.from(csv))),m=toRecords([SIMPLE,...DEMO]);
 assert.deepEqual(x.records,m);assert.deepEqual(c.records,m);assert.equal(x.label,'Excel sheet: Data');
 for(const direction of ['low','high'])for(const method of METHODS)for(const mode of MODES){
  const opts={...settings,direction,method,mode};assert.deepEqual(audit(x.records,opts),audit(m,opts));assert.deepEqual(audit(c.records,opts),audit(m,opts));
 }
});
test('full 12-column adapter preserves canonical engine records',()=>{
 const m=toRecords([SIMPLE,...DEMO]),long=[FULL,...m.map(r=>FULL.map(k=>r[k]))];assert.deepEqual(toRecords(csvMatrix(csvEncode(long))),m);
 const opts={...settings,method:'Minimax',mode:'daily_eligible'},r=audit(m,opts);
 assert.deepEqual(r.rows.map(x=>[x.missed,x.false_alarms,x.cost,x.issued]),[[1,2,7,5],[0,0,0,5]]);
 assert.equal(r.reversals[0].reversals,1);
 assert.equal(csvMatrix(resultCSV(r)).length,3);
});
test('Excel serials converted correctly for both calendar systems',()=>{
 const testRows=DEMO.map(r=>[...r]);for(const r of testRows)r[1]=(Date.parse(r[1])-Date.UTC(1899,11,30))/86400000;
 assert.deepEqual(toRecords([SIMPLE,...testRows],{excelDates:true}),toRecords([SIMPLE,...DEMO]));
 const d1904=DEMO.map(r=>[...r]);for(const r of d1904)r[1]=(Date.parse(r[1])-Date.UTC(1904,0,1))/86400000;
 assert.deepEqual(toRecords([SIMPLE,...d1904],{excelDates:true,epoch1904:true}),toRecords([SIMPLE,...DEMO]));
 assert.throws(()=>toRecords([SIMPLE,['calibration',60,'x',1,1,1,1]],{excelDates:true}),/date serial/);
});
test('invalid data fails visibly',async()=>{
 assert.throws(()=>toRecords([['foo'],['x']]),/supported header/);
 const missing=DEMO.map(r=>[...r]);missing[0][4]='';assert.throws(()=>audit(toRecords([SIMPLE,...missing]),settings),/Missing ref_1/);
 const dup=[...DEMO,DEMO[0]];assert.throws(()=>audit(toRecords([SIMPLE,...dup]),settings),/Duplicate key/);
 const dates=DEMO.map(r=>[...r]);dates[0][1]='2025-01-04';assert.throws(()=>audit(toRecords([SIMPLE,...dates]),settings),/Chronological split/);
 await assert.rejects(readInput(file('data.xls',template),{parseXml}),/\.xlsx/);
 await assert.rejects(xlsxMatrix(new Uint8Array(42).buffer,{parseXml}),/Invalid XLSX/);
 const altered=new Uint8Array(template);altered[52]^=1;await assert.rejects(xlsxMatrix(altered.buffer,{parseXml}));
});
test('result CSV protects spreadsheet formula-like strings and preserves numeric negatives',()=>{
 const r=audit(toRecords([SIMPLE,...DEMO],{modelA:'=HYPERLINK',modelB:'Good'}),settings);const csv=resultCSV(r);assert(csv.includes("'=HYPERLINK"));assert(csv.includes('loss_1000'));assert(csvEncode([[0,-1,'=danger']],{safe:true})==='0,-1,\'=danger\r\n');
});
