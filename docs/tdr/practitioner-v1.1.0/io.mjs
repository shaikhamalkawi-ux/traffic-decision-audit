/* TDR-Bench practitioner input adapter v1.1.0 (CC0). Frozen evaluator v1.0.0 unchanged. */
import {parseCSV} from '../v1.0.0/tdr.mjs';
export const SIMPLE=['partition','date','item','observed','reference','forecast_A','forecast_B'];
export const FULL=['model','partition','date','batch','item','horizon','eligible','forecast','observed','ref_1','ref_2','ref_3'];
export const MAX_ROWS=50000, MAX_FILE=20*1024*1024;
export const DEMO=[
 ['calibration','2025-01-01','Q1',8.0,8.4,8.2,6.8],
 ['calibration','2025-01-01','Q2',9.6,9.4,10.1,8.7],
 ['calibration','2025-01-01','Q3',10.4,10.6,9.9,11.7],
 ['calibration','2025-01-01','Q4',12.0,11.6,11.8,13.1],
 ['calibration','2025-01-02','Q1',8.6,8.7,8.8,7.7],
 ['calibration','2025-01-02','Q2',12.3,12.0,12.1,13.4],
 ['test','2025-01-03','Q1',9.8,9.7,10.1,8.4],
 ['test','2025-01-03','Q2',10.1,10.2,9.9,11.3],
 ['test','2025-01-03','Q3',8.5,8.6,8.7,7.2],
 ['test','2025-01-03','Q4',12.1,11.8,11.9,13.0],
 ['test','2025-01-03','Q5',9.7,9.5,10.2,8.8],
 ['test','2025-01-03','Q6',10.4,10.5,9.8,11.9]
];
const assert=(p,m)=>{if(!p)throw Error(m)};
export function csvEncode(matrix,{safe=false}={}){return matrix.map(row=>row.map(v=>{
 let s=String(v??'');if(safe&&typeof v==='string'&&/^[\s]*[=+\-@]/.test(s))s="'"+s;
 return /[",\r\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;
}).join(',')).join('\r\n')+'\r\n'}
/* Strict CSV parser for header detection; original evaluator validates all long records. */
export function csvMatrix(text){
 let rows=[],row=[],s='',quoted=false,closed=false;
 text=String(text).replace(/^\uFEFF/,'');
 for(let i=0;i<text.length;i++){
  const c=text[i];if(quoted){if(c==='"'){if(text[i+1]==='"'){s+='"';i++;}else{quoted=false;closed=true;}}else s+=c;continue;}
  if(c===','){row.push(s);s='';closed=false;}
  else if(c==='\n'||c==='\r'){if(c==='\r'&&text[i+1]==='\n')i++;row.push(s);if(row.some(x=>x.trim()!==''))rows.push(row);row=[];s='';closed=false;}
  else if(c==='"'&&s===''&&!closed)quoted=true;
  else{assert(c!=='"'&&!closed,'Malformed CSV field');s+=c;}
 }
 assert(!quoted,'Unclosed CSV quote');row.push(s);if(row.some(x=>x.trim()!==''))rows.push(row);
 assert(rows.length>=2,'File has no data rows');assert(rows.length<=MAX_ROWS+1,'Too many input rows (limit 50,000).');
 return rows;
}
function normDate(s,epoch1904=false){
 const raw=String(s??'').trim();if(/^\d{4}-\d{2}-\d{2}$/.test(raw))return raw;
 if(/^\d{4}-\d{2}-\d{2}T00:00:00(?:\.0+)?Z?$/.test(raw))return raw.slice(0,10);
 if(/^\d{1,6}(?:\.0+)?$/.test(raw)){
  const x=Number(raw);assert(x>=(epoch1904?0:1)&&(epoch1904||x!==60),'Invalid Excel date serial');
  const days=epoch1904?x:x-(x>=60?1:0);return new Date(Date.UTC(epoch1904?1904:1899,epoch1904?0:11,epoch1904?1:31)+days*86400000).toISOString().slice(0,10);
 } return raw;
}
export function toRecords(matrix,{horizon='60',modelA='Model A',modelB='Model B',excelDates=false,epoch1904=false}={}){
 const raw=matrix.filter(r=>r.some(v=>String(v??'').trim()!==''));
 assert(raw.length>=2,'Provide a header and at least one data row.');assert(raw.length<=MAX_ROWS+1,'Too many input rows (limit 50,000).');
 const head=raw[0].map(x=>String(x??'').trim());assert(new Set(head.filter(Boolean)).size===head.filter(Boolean).length,'Duplicate column header.');
 const simple=SIMPLE.every(c=>head.includes(c)),full=FULL.every(c=>head.includes(c));
 assert(simple!==full,'Use one supported header: the 7-column simple template or the 12-column full schema.');
 const names=simple?SIMPLE:FULL,ix=names.map(c=>head.indexOf(c));
 const records=raw.slice(1).map((row,i)=>{assert(row.slice(head.length).every(v=>String(v??'').trim()===''),'Extra data at row '+(i+2));return Object.fromEntries(names.map((k,j)=>[k,String(row[ix[j]]??'').trim()]));});
 if(excelDates)for(const r of records)r.date=normDate(r.date,epoch1904);
 if(full)return parseCSV(csvEncode([FULL,...records.map(r=>FULL.map(k=>r[k]))]));
 assert(String(horizon).trim()&&String(modelA).trim()&&String(modelB).trim()&&modelA.trim()!==modelB.trim(),'Use two distinct model names and a common horizon.');
 const out=[];for(const r of records){
   const base={partition:r.partition,date:r.date,batch:'B0',item:r.item,horizon:String(horizon),eligible:'1',observed:r.observed,ref_1:r.reference,ref_2:r.reference,ref_3:r.reference};
   out.push({...base,model:modelA,forecast:r.forecast_A},{...base,model:modelB,forecast:r.forecast_B});
 }return out;
}
/* ZIP via bounded central directory; no third-party downloads, no macros or external links. */
const decoder=new TextDecoder('utf-8',{fatal:true});
function crc32(bytes){let crc=-1;for(const b of bytes){crc^=b;for(let i=0;i<8;i++)crc=(crc>>>1)^((crc&1)?0xedb88320:0);}return (crc^-1)>>>0;}
async function archive(buffer){
 const a=new Uint8Array(buffer),d=new DataView(a.buffer,a.byteOffset,a.byteLength);
 assert(a.length>=22&&a.length<=MAX_FILE,'XLSX must be a valid ZIP, up to 20 MB.');
 let end=-1;for(let i=a.length-22;i>=Math.max(0,a.length-65557);i--)if(d.getUint32(i,true)===0x06054b50&&i+22+d.getUint16(i+20,true)===a.length){end=i;break;}
 assert(end>=0,'Invalid XLSX ZIP directory.');
 assert(d.getUint16(end+4,true)===0&&d.getUint16(end+6,true)===0,'Multi-disk XLSX not supported.');
 const count=d.getUint16(end+10,true),size=d.getUint32(end+12,true);let p=d.getUint32(end+16,true);
 assert(count<=5000&&p+size<=end,'Unsupported XLSX ZIP directory.');const map=new Map();
 for(let i=0;i<count;i++){
  assert(p+46<=end&&d.getUint32(p,true)===0x02014b50,'Invalid XLSX ZIP entry.');
  const flags=d.getUint16(p+8,true),method=d.getUint16(p+10,true),crc=d.getUint32(p+16,true),comp=d.getUint32(p+20,true),raw=d.getUint32(p+24,true),len=d.getUint16(p+28,true),extra=d.getUint16(p+30,true),comm=d.getUint16(p+32,true),offset=d.getUint32(p+42,true);
  assert(p+46+len+extra+comm<=end,'Invalid ZIP entry length.');const name=decoder.decode(a.subarray(p+46,p+46+len));assert(!map.has(name),'Duplicate ZIP entry.');map.set(name,{flags,method,crc,comp,raw,offset});p+=46+len+extra+comm;
 }
 let total=0;
 return async name=>{
  const e=map.get(name);assert(e,'XLSX missing '+name);assert(!(e.flags&1)&&[0,8].includes(e.method),'Encrypted or unsupported Excel entry.');
  assert(e.raw<=50*1024*1024&&(total+=e.raw)<=100*1024*1024,'Excel decompression size limit exceeded.');
  const o=e.offset;assert(o+30<=a.length&&d.getUint32(o,true)===0x04034b50,'Invalid Excel ZIP local entry.');
  const start=o+30+d.getUint16(o+26,true)+d.getUint16(o+28,true);assert(start+e.comp<=a.length,'Invalid compressed length.');
  let bytes=a.subarray(start,start+e.comp);
  if(e.method===8){
   assert(typeof DecompressionStream==='function','This browser cannot unpack XLSX. Save as CSV instead.');
   const reader=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw')).getReader(),chunks=[];let n=0;
   for(;;){const {done,value}=await reader.read();if(done)break;n+=value.length;if(n>e.raw){await reader.cancel();throw Error('Excel entry exceeds declared size.');}chunks.push(value);}
   bytes=new Uint8Array(n);let q=0;for(const c of chunks){bytes.set(c,q);q+=c.length;}
  }
  assert(bytes.length===e.raw&&crc32(bytes)===e.crc,'Excel ZIP checksum mismatch.');
  return decoder.decode(bytes);
 };
}
function nativeXml(text){assert(!/<!DOCTYPE|<!ENTITY/i.test(text),'Unsupported XML entity declaration.');const d=new DOMParser().parseFromString(text,'application/xml');assert(!d.querySelector('parsererror'),'Invalid Excel XML.');return d;}
const nodes=(el,tag)=>Array.from(el.getElementsByTagNameNS('*',tag));
const first=(el,tag)=>nodes(el,tag)[0];
function targetPath(target){
 assert(target&&!/[:\\?#]/.test(target),'Unsupported Excel relationship.');const bits=(target.startsWith('/')?target.slice(1):'xl/'+target).split('/'),out=[];
 for(const bit of bits){if(bit==='..'){assert(out.length,'Invalid relationship path.');out.pop();}else if(bit!=='.'&&bit!=='')out.push(bit);}
 return out.join('/');
}
function colIndex(ref){const m=/^([A-Z]+)[1-9]\d*$/.exec(ref);assert(m,'Invalid Excel cell address.');let i=0;for(const c of m[1])i=i*26+c.charCodeAt(0)-64;assert(i<=256,'Excel input exceeds 256 columns.');return i-1;}
export async function xlsxMatrix(buffer,{parseXml=nativeXml}={}){
 const read=await archive(buffer),wb=parseXml(await read('xl/workbook.xml')),rels=parseXml(await read('xl/_rels/workbook.xml.rels'));
 const relationships=new Map(nodes(rels,'Relationship').map(r=>[r.getAttribute('Id'),r]));
 const sheets=nodes(wb,'sheet');assert(sheets.length,'Workbook has no worksheets.');
 const s=sheets.find(x=>x.getAttribute('name')==='Data')??sheets[0];
 const id=s.getAttributeNS('http://schemas.openxmlformats.org/officeDocument/2006/relationships','id')||s.getAttribute('r:id');
 const rel=relationships.get(id);assert(rel&&rel.getAttribute('TargetMode')!=='External','Unsupported worksheet relationship.');
 const sheet=parseXml(await read(targetPath(rel.getAttribute('Target'))));
 const ssRel=[...relationships.values()].find(x=>x.getAttribute('Type')?.endsWith('/sharedStrings'));
 let strings=[];if(ssRel){assert(ssRel.getAttribute('TargetMode')!=='External','External shared strings not supported.');const ss=parseXml(await read(targetPath(ssRel.getAttribute('Target'))));strings=nodes(ss,'si').map(si=>nodes(si,'t').map(t=>t.textContent).join(''));}
 const rows=[];for(const row of nodes(sheet,'row')){
  const cells=nodes(row,'c'),arr=[];if(!cells.length)continue;
  for(const c of cells){
   const idx=colIndex(c.getAttribute('r')),t=c.getAttribute('t')||'n',v=first(c,'v')?.textContent??'';
   assert(!first(c,'f'),'Formula cells are not accepted: paste values in Excel first.');
   assert(t!=='e','Excel error cell '+c.getAttribute('r'));
   if(t==='s'){const j=Number(v);assert(v!==''&&Number.isInteger(j)&&j>=0&&j<strings.length,'Invalid shared string index.');arr[idx]=strings[j];}
   else if(t==='inlineStr')arr[idx]=nodes(c,'t').map(x=>x.textContent).join('');
   else if(t==='b')arr[idx]=v==='1'?'true':'false';
   else{assert(['n','str','d'].includes(t),'Unsupported Excel cell type.');arr[idx]=v;}
  }
  const dense=Array.from(arr,x=>x??'');if(dense.some(v=>String(v).trim()!==''))rows.push(dense);
  assert(rows.length<=MAX_ROWS+1,'Too many input rows (limit 50,000).');
 }
 const epoch1904=['1','true'].includes(first(wb,'workbookPr')?.getAttribute('date1904'));
 return {matrix:rows,sheet:s.getAttribute('name'),epoch1904};
}
export async function readInput(file,opts={}){
 assert(file&&file.size<=MAX_FILE,'Choose a CSV or XLSX file up to 20 MB.');
 if(/\.xlsx$/i.test(file.name)){const x=await xlsxMatrix(await file.arrayBuffer(),opts);return {records:toRecords(x.matrix,{...opts,excelDates:true,epoch1904:x.epoch1904}),label:'Excel sheet: '+x.sheet};}
 assert(/\.csv$/i.test(file.name),'Choose .csv or .xlsx (not legacy .xls or .xlsm).');
 return {records:toRecords(csvMatrix(await file.text()),opts),label:'CSV file'};
}
export function resultCSV(result){
 const fields=['model','horizon','calibration','candidates','eligible','issued','scored_issued','missed','false_alarms','cost','MAE','RMSE','issued_fraction','scored_fraction','loss_1000','loss_1000_scored'];
 const settings=['threshold','direction','quota','ratio','method','mode'];
 return '\uFEFF'+csvEncode([[...fields,...settings],...result.rows.map(r=>[...fields.map(k=>r[k]),...settings.map(k=>result.settings[k])])],{safe:true});
}
