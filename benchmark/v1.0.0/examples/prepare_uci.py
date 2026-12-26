"""Small chronological, causal next-day CO demo from UCI Air Quality (CC BY 4.0).
Usage: python examples/prepare_uci.py /path/to/air+quality.zip
"""
import csv, datetime as dt, hashlib, io, pathlib, statistics, sys, zipfile
src=pathlib.Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()=="d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a", "Source archive differs"
data={}
with zipfile.ZipFile(src) as z:
    for r in csv.DictReader(io.TextIOWrapper(z.open("AirQualityUCI.csv"),encoding="latin1"),delimiter=";"):
        if not r["Date"]: continue
        t=dt.datetime.strptime(r["Date"]+" "+r["Time"],"%d/%m/%Y %H.%M.%S")
        x=float(r["CO(GT)"].replace(",","."))
        assert t not in data
        data[t]=x if x!=-200 else None
def values(ts): return [data[t] for t in ts if data.get(t) is not None]
start=dt.datetime(2004,4,1)
out=pathlib.Path(__file__).with_name("uci_co_day_ahead.csv")
with out.open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow("model,partition,date,batch,item,horizon,eligible,forecast,observed,ref_1,ref_2,ref_3".split(","))
    for k in range(61):
        day=start+dt.timedelta(days=k); part="calibration" if k<30 else "test"
        prev=values(day-dt.timedelta(hours=i) for i in range(1,25))
        if not prev:continue
        # All reference inputs and forecasts use timestamps strictly before day.
        prior_mean=statistics.mean(prev); last=prev[0]
        for h in range(24):
            t=day+dt.timedelta(hours=h); lag=t-dt.timedelta(days=1)
            hist=values(t-dt.timedelta(days=i) for i in range(1,8))
            if not hist:continue
            seasonal=statistics.mean(hist); yesterday=data.get(lag)
            if yesterday is None:yesterday=seasonal
            obs=data.get(t)
            for m,p in [("PreviousDayHour",yesterday),("SevenDayHourMean",seasonal),("PreviousDayMean",prior_mean)]:
                w.writerow([m,part,day.date(),"00:00",f"{h:02d}","next_day_24_slots",int(obs is not None),f"{p:.9f}","" if obs is None else f"{obs:.9f}",f"{last:.9f}",f"{seasonal:.9f}",f"{prior_mean:.9f}"])
print(out)
