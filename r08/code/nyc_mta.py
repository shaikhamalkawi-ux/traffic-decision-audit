"""R07 preserved predictions, R08 facility-direction-hour match; NOT same sensor or as-of MTA feed."""
from pathlib import Path
import zipfile,json,math
import pandas as pd,numpy as np
from scipy.stats import spearmanr
P=Path(__file__).resolve().parents[1];O=P/'results';B=P/'baseline/R07_release/R07';I=P/'inputs'
cross={'4456496':23,'4456501':28}
m=pd.read_csv(I/'mta_hourly.csv');m=m[((m.facility_id==23)&(m.direction=='Southbound to Queens'))|((m.facility_id==28)&(m.direction=='Northbound to Manhattan'))].copy();m['day']=m.date.str[:10];m=m[~m.day.eq('2024-03-10')];assert not m.duplicated(['facility_id','day','hour']).any()
a=pd.read_parquet(B/'early_nyc.parquet');a=a[a.link_id.astype(str).isin(cross)].copy()
with zipfile.ZipFile(B/'inputs/R07_Fresh_NYC_Chicago_Raw_and_Provenance.zip') as z:
 a=pd.concat([a]+[pd.read_csv(z.open(f'fresh/nyc_{i}_MayAug.csv')) for i in cross],ignore_index=True)
a['link']=a.link_id.astype(str);a['ts']=pd.to_datetime(a.data_as_of,format='mixed');a['day']=a.ts.dt.strftime('%Y-%m-%d');a=a[(a.speed>0)&(a.travel_time>0)&(a.day!='2024-03-10')];a['slot']=a.ts.dt.floor('5min')
x=a.groupby(['link','slot'],as_index=False).speed.median();x['day']=x.slot.dt.strftime('%Y-%m-%d');x['hour']=x.slot.dt.hour
h=x.groupby(['link','day','hour'],as_index=False).agg(speed=('speed','median'),slots=('speed','size'));h=h[h.slots>=6];h['facility_id']=h.link.map(cross)
j=h.merge(m,on=['facility_id','day','hour'],how='inner',validate='one_to_one');j.to_csv(O/'nyc_matched_hours.csv.gz',index=False,compression='gzip')
train=j[j.day<'2024-03-14'];med=train.groupby('link').volume.median().to_dict();out=[]
for link,r in j.groupby('link'):
 out.append({'link':link,'facility_id':cross[link],'facility':r.facility.iloc[0],'direction':r.direction.iloc[0],'matched_hours':len(r),'speed_eligible_hours':int((h.link==link).sum()),'matched_days':r.day.nunique(),'train_hours':int((r.day<'2024-03-14').sum()),'training_volume_median':med[link],'spearman_all':float(spearmanr(r.speed,r.volume).statistic),'scope':'facility/destination/hour only, independent DOT speed and MTA count; not co-located detector'})
pd.DataFrame(out).to_csv(O/'nyc_hourly_summary.csv',index=False)
q=pd.read_parquet(B/'results/r07_nyc_queries.parquet');q=q[(q.model=='MLP')&(q.pred_graph=='distance')&(q.ref_graph=='distance')&(q.horizon==60)&q.eligible].copy();q['link']=q.link.astype(str)
result=[];ledger=[]
for seed,g in q.groupby('seed'):
 c=g[g.partition=='calibration'];d=c.truth-c.ref;L=max(0,np.quantile(-d,.9,method='higher'));U=max(0,np.quantile(d,.9,method='higher'))
 t=g[(g.partition=='fresh_test')&g.link.isin(cross)].copy();t['facility_id']=t.link.map(cross);t['hour']=t.target_slot//12
 t=t.merge(m[['facility_id','day','hour','volume']],on=['facility_id','day','hour'],how='inner',validate='many_to_one')
 t['prev_hour']=t.origin_slot//12-1;t['prev_day']=t.day;t.loc[t.prev_hour<0,'prev_day']=(pd.to_datetime(t.loc[t.prev_hour<0,'day'])-pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d');t['prev_hour']%=24
 t=t.merge(m[['facility_id','day','hour','volume']].rename(columns={'day':'prev_day','hour':'prev_hour','volume':'prior_volume'}),on=['facility_id','prev_day','prev_hour'],how='inner',validate='many_to_one');t['stratum']=np.where(t.prior_volume>t.link.map(med),'high','low');t['alert']=t.pred<=.7;t['fc']=(~t.alert)&(t.truth<=.7);t['fa']=t.alert&(t.truth>.7);t['slack']=np.where(t.alert,.7-(t.ref+U),(t.ref-L)-.7)
 ledger.append(t[['seed','day','link','origin_slot','target_slot','facility_id','volume','prior_volume','stratum','pred','truth','ref','slack']])
 for day,g1 in t.groupby('day'):
  n=math.floor(.9*len(g1));g1=g1.copy();g1['proxy']=np.where(g1.slack>1e-12,0,np.where(g1.alert,1,5));g1['key']=np.arange(len(g1))
  for method,sel in [('Directional',g1.sort_values(['slack','key'],ascending=[False,True]).head(n)),('Minimax',g1.sort_values(['proxy','slack','key'],ascending=[True,False,True]).head(n))]:
   for st in ['all','low','high']:
    a1=g1 if st=='all' else g1[g1.stratum==st];b1=sel if st=='all' else sel[sel.stratum==st]
    result.append({'seed':seed,'day':day,'method':method,'stratum':st,'eligible':len(a1),'released':len(b1),'fc':int(b1.fc.sum()),'fa':int(b1.fa.sum()),'cost':int(5*b1.fc.sum()+b1.fa.sum())})
r=pd.DataFrame(result);r.to_csv(O/'nyc_reanalysis_daily.csv',index=False);r.groupby(['method','stratum'],as_index=False)[['eligible','released','fc','fa','cost']].sum().to_csv(O/'nyc_reanalysis.csv',index=False);pd.concat(ledger).to_csv(O/'nyc_query_match.csv.gz',index=False,compression='gzip')
geo=json.loads((B/'results/nyc_geometry.json').read_text());from math import radians,sin,cos,asin,sqrt
def dist(p,q):
 a,b=map(radians,p);c,d=map(radians,q);return 2*6371000*asin(sqrt(sin((c-a)/2)**2+cos(a)*cos(c)*sin((d-b)/2)**2))
es=[]
for a,b,decision,why in [('4456498','4456496','accept','same provider BWB S Toll Plaza endpoint and southbound'),('4616246','4616247','accept','same provider Castle Hill Avenue endpoint and northbound'),('4616250','4456498','reject','opposite directions and mismatched endpoint names')]:
 es.append({'from':a,'to':b,'from_name':geo[a]['name'],'to_name':geo[b]['name'],'endpoint_gap_m':dist(geo[a]['latlon'][-1],geo[b]['latlon'][0]),'decision':decision,'reason':why,'scope':'provider link endpoint continuity only'})
pd.DataFrame(es).to_csv(O/'nyc_endpoint_witnesses.csv',index=False)
print(pd.DataFrame(out).to_string(index=False));print(pd.read_csv(O/'nyc_reanalysis.csv').to_string(index=False))
