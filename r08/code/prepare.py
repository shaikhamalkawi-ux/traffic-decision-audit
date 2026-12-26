"""Generate training-selected matrices, retaining exact source and network evidence."""
from pathlib import Path
import json,gzip,hashlib,math,sys
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];I=P/'inputs';O=P/'results'
def save(name,sp,vol,valid,ids,dates,step,train,cal,edges,meta,groups=None):
 n=len(ids);assert sp.shape==vol.shape==valid.shape and sp.shape==(len(dates)*1440//step,n);assert len(set(ids))==n
 ntrain=train*1440//step;frac=valid[:ntrain].mean(axis=0);keep=frac>=.6;kept=[str(ids[i]) for i in range(n) if keep[i]];assert len(kept)>=4
 if groups is None:groups=['all']*n
 out={'source':name,'resolution_min':step,'initial_ids':[str(i) for i in ids],'retained_ids':kept,'training_availability':dict(zip(map(str,ids),map(float,frac))),'train_days':train,'calibration_days':cal,'test_days':len(dates)-train-cal,'start':str(dates[0]),'end':str(dates[-1]),'joint_valid_all':int(valid.sum()),'joint_valid_retained':int(valid[:,keep].sum()),'joint_valid_test':int(valid[(train+cal)*1440//step:,keep].sum()),**meta}
 np.savez_compressed(O/f'{name}_prepared.npz',speed=np.where(valid,sp,np.nan)[:,keep],volume=np.where(valid,vol,np.nan)[:,keep],ids=np.array(kept),dates=np.array(dates,dtype=str),step=step,train=train,cal=cal,groups=np.array(groups,dtype=str)[keep])
 # UK edge concatenation across removed stations preserves original node chain, not proximity. 
 if name=='uk':
  D={e['upstream']:e for e in edges};out_edges=[]
  for a in kept:
   b=a;length=0.;nodes=[];orig=[];seen={a}
   while b in D:
    e=D[b];length+=e['distance_m'];nodes.extend(e['nodes']);orig.append([e['upstream'],e['downstream']]);b=e['downstream']
    assert b not in seen;seen.add(b)
    if b in kept:
     out_edges.append({'upstream':a,'downstream':b,'distance_m':length,'segment_witnesses':orig,'road':e['road'],'carriageway':e['carriageway'],'map_historical':e['map_historical']});break
 else: out_edges=[e for e in edges if str(e['upstream']) in kept and str(e['downstream']) in kept]
 out['directed_edges']=len(out_edges);out['retained_groups']=pd.Series(np.array(groups)[keep]).value_counts().to_dict();(O/f'{name}_edges_retained.json').write_text(json.dumps(out_edges,indent=2));(O/f'{name}_intake.json').write_text(json.dumps(out,indent=2));print(name,len(kept),len(out_edges),out['joint_valid_retained'],out['joint_valid_test'],flush=True)
def uk():
 sites=json.loads((O/'uk_all_chain_sites.json').read_text());edges=json.loads((O/'uk_all_chain_edges.json').read_text());m={x['site']:x for x in json.loads((I/'webtris_manifest.json').read_text())['reports']}
 dates=pd.date_range('2024-06-01','2024-08-31');idx=pd.MultiIndex.from_product([dates,range(96)],names=['date','slot']);sp=[];vol=[];va=[];qc=[];rowct=0
 for s in sites:
  sid=s['Id'];r=m[sid]
  if r['status']!='downloaded':sp.append(np.full(len(idx),np.nan));vol.append(np.full(len(idx),np.nan));va.append(np.zeros(len(idx),bool));qc.append({'site':sid,'status':'unavailable'});continue
  b=gzip.decompress((I/'webtris'/r['file']).read_bytes());assert hashlib.sha256(b).hexdigest()==r['sha256_raw'];d=pd.DataFrame(json.loads(b)['Rows']);assert len(d)==r['rows'] and d['Site Name'].eq(s['Name']).all();rowct+=len(d)
  d['date']=pd.to_datetime(d['Report Date']).dt.normalize();d['slot']=pd.to_numeric(d['Time Interval']);assert not d.duplicated(['date','slot']).any();d=d.set_index(['date','slot']).reindex(idx)
  v=pd.to_numeric(d['Total Volume'],errors='coerce').to_numpy();y=pd.to_numeric(d['Avg mph'],errors='coerce').to_numpy();bins=d[['0 - 520 cm','521 - 660 cm','661 - 1160 cm','1160+ cm']].apply(pd.to_numeric,errors='coerce')
  sm=bins.sum(axis=1,min_count=4).to_numpy();match=np.isfinite(sm)&np.isfinite(v)&(sm==v);valid=(y>0)&(v>0)&match
  sp.append(y);vol.append(v);va.append(valid);qc.append({'site':sid,'rows':r['rows'],'nonmissing_speed':int(np.isfinite(y).sum()),'nonmissing_volume':int(np.isfinite(v).sum()),'length_bin_sum_match':int(match.sum()),'bin_sum_mismatch':int((np.isfinite(sm)&np.isfinite(v)&(sm!=v)).sum()),'joint_valid':int(valid.sum()),'training_valid':int(valid[:55*96].sum())})
 pd.DataFrame(qc).to_csv(O/'uk_site_quality.csv',index=False)
 save('uk',np.column_stack(sp),np.column_stack(vol),np.column_stack(va),[s['Id'] for s in sites],dates.strftime('%Y-%m-%d'),15,55,18,edges,{'downloaded_records':rowct,'downloaded_sites':sum(x['status']=='downloaded' for x in m.values()),'map_candidate_count':len(sites),'map_candidate_edges':len(edges),'bin_sum_mismatch':sum(x.get('bin_sum_mismatch',0) for x in qc),'scope':'strict positive speed and count; all four vehicle length bins sum exactly to total; historical OSM node chains'},[s['road']+'_'+s['carriageway'] for s in sites])
def pems():
 a=np.load(I/'pems08.npz',allow_pickle=False)['data'];assert a.shape==(17856,170,3);s=a[:,:,2];v=a[:,:,0];valid=(s>0)&(v>0)&np.isfinite(s)&np.isfinite(v);E=pd.read_csv(I/'pems08.csv');assert E[['from','to']].min().min()>=0 and E[['from','to']].max().max()<170 and (E['cost']>0).all()
 edges=[{'upstream':str(int(r['from'])),'downstream':str(int(r['to'])),'distance_benchmark':float(r['cost'])} for _,r in E.iterrows() if r['from']!=r['to']]
 dates=pd.date_range('2016-07-01','2016-08-31');assert len(dates)==62
 save('pems08',s,v,valid,list(range(170)),dates.strftime('%Y-%m-%d'),5,37,12,edges,{'array_shape':list(a.shape),'raw_station_intervals':a.shape[0]*a.shape[1],'negative_or_zero_speed_volume':int((~valid).sum()),'edge_csv_rows':len(E),'scope':'public processed PeMS benchmark, flow and speed paired channels; supplied from/to graph is not independently verified highway direction or source raw sensor observations'})
def aarhus():
 m=json.loads((I/'aarhus_manifest.json').read_text());ids=m['selected_ids'];reps={r['id']:r for r in m['files']};dates=pd.date_range('2014-03-01','2014-05-31');idx=pd.date_range(dates[0],dates[-1]+pd.Timedelta(hours=23,minutes=55),freq='5min');sp=[];vol=[];va=[];qc=[];raw=0
 for sid in ids:
  r=reps[sid];b=gzip.decompress((I/'aarhus'/r['file']).read_bytes());assert hashlib.sha256(b).hexdigest()==r['sha256_raw'];d=pd.read_csv(__import__('io').BytesIO(b));assert d.REPORT_ID.astype(str).eq(sid).all();raw+=len(d);d['time']=pd.to_datetime(d.TIMESTAMP);d=d[d.time.between(idx[0],idx[-1])];d=d[d.time.isin(idx)];d=d.drop_duplicates(['time','status','avgSpeed','vehicleCount']);dup=int(d.duplicated('time',keep=False).sum());d=d[~d.duplicated('time',keep=False)].set_index('time').reindex(idx)
  y=pd.to_numeric(d.avgSpeed,errors='coerce').to_numpy();v=pd.to_numeric(d.vehicleCount,errors='coerce').to_numpy();valid=d.status.eq('OK').to_numpy()&(y>0)&(v>0)&np.isfinite(y)&np.isfinite(v);sp.append(y);vol.append(v);va.append(valid);qc.append({'id':sid,'conflicting_timestamp_rows':dup,'joint_valid':int(valid.sum()),'train_valid':int(valid[:55*288].sum())})
 pd.DataFrame(qc).to_csv(O/'aarhus_site_quality.csv',index=False)
 edges=json.loads((O/'aarhus_edges.json').read_text());edges=[e for e in edges if e['upstream'] in ids and e['downstream'] in ids]
 save('aarhus',np.column_stack(sp),np.column_stack(vol),np.column_stack(va),ids,dates.strftime('%Y-%m-%d'),5,55,18,edges,{'raw_archive_rows':raw,'downloaded_reports':len(reps),'scope':'CityPulse same report and timestamp, positive reported speed and Bluetooth probe count; count not total flow; provider endpoint graph not turn-certified; clock as recorded'})
if __name__=='__main__':
 for a in sys.argv[1:]:
  if a=='uk':uk()
  if a=='pems08':pems()
  if a=='aarhus':aarhus()
