"""Build/check the two practical historical cases from public aggregate data.

Run from any location; uses only public R08 and R10 aggregates, not raw data.
Usage: python r10/code/build_worked_examples.py [--check]
"""
import argparse
import base64
import csv
import gzip
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PAGE=ROOT/"docs/r10.html"
START="<!-- WORKED_EXAMPLES_START -->"
END="<!-- WORKED_EXAMPLES_END -->"
def uk_data():
    with (ROOT/"r08/results/uk_aggregate.csv").open(newline="") as f:
        rows={r["method"]:r for r in csv.DictReader(f) if
              r["source"]=="uk" and r["family"]=="HGB" and r["variant"]=="directed_volume"
              and r["horizon"]=="60" and float(r["ratio"])==5 and float(r["quota"])==.9
              and r["method"] in {"Direct","Minimax"}}
    assert set(rows)=={"Direct","Minimax"}
    return [(k,*[int(rows[k][c]) for c in ["eligible","released","fc","fa","cost"]],None)
            for k in ("Direct","Minimax")]

def aarhus_data():
    js=(ROOT/"docs/r10_data/aarhus.js").read_text()
    encoded=re.search(r'window\.TDR_DATA\["aarhus"\]="([^"]+)"',js).group(1)
    data=json.loads(gzip.decompress(base64.b64decode(encoded)))
    rows={r[0]:r for r in data if r[0] in {"GraphWaveNet","STAEformer"} and
          r[1:6]==[60,"daily_eligible","Minimax",5,.9]}
    assert set(rows)=={"GraphWaveNet","STAEformer"}
    return [(k,rows[k][7],rows[k][9],rows[k][10],rows[k][11],rows[k][12],rows[k][13])
            for k in ("GraphWaveNet","STAEformer")]

def checked(rows):
    a,b=rows
    assert a[1:3]==b[1:3]
    for _,n,released,fc,fa,cost,_ in rows:
        assert 0<=fc+fa<=released<=n and cost==5*fc+fa
    return 100*(a[5]-b[5])/a[5]

def table(rows,with_mae=False):
    header="<tr><th scope=\"col\">Result</th>"+"".join(
        f'<th scope="col">{r[0].replace("GraphWaveNet","Graph WaveNet")}</th>' for r in rows)+"</tr>"
    fields=[("Released decisions",2,lambda x:f"{x:,}"),("Missed alerts",3,lambda x:f"{x:,}"),
            ("False alerts",4,lambda x:f"{x:,}"),("Weighted loss units",5,lambda x:f"{x:,}")]
    if with_mae:fields.insert(1,("Forecast MAE",6,lambda x:f"{x:.5f}"))
    body="".join("<tr>"+f'<th scope="row">{label}</th>'+"".join(
        f'<td>{fmt(r[idx])}</td>' for r in rows)+"</tr>" for label,idx,fmt in fields)
    return f'<div class="tablewrap"><table><thead>{header}</thead><tbody>{body}</tbody></table></div>'

def markup():
    uk,dk=uk_data(),aarhus_data()
    pu,pd=checked(uk),checked(dk)
    assert uk[0][1:6]==(41820,37595,809,602,4647)
    assert uk[1][1:6]==(41820,37595,779,327,4222)
    assert dk[0][1:6]==(2281,2044,260,195,1495)
    assert dk[1][1:6]==(2281,2044,207,258,1293)
    assert dk[0][-1]<dk[1][-1] and dk[0][5]>dk[1][5]
    return f'''<section id="worked-examples">
<h2>Start here: two real-world examples</h2>
<p>Imagine a traffic analyst choosing which low-speed warnings to issue one hour ahead. Missing a low-speed event is assigned five times the loss of a false warning. Both examples use a nominal 90% daily release budget and observed historical speeds.</p>
<div class="case-grid">
<article class="case-card"><h3>UK · M4/M5 motorways</h3><p class="case-lead"><strong>{pu:.1f}% lower loss</strong><span>Same forecast model, better decision ordering</span></p>
<p>Compare direct margin ordering with minimax ordering for the same HGB directed-volume forecasts: {uk[0][1]:,} eligible forecast queries pooled across five repeated seeds.</p>
{table(uk)}
<p><strong>What to choose:</strong> minimax here missed fewer low-speed events and produced fewer false warnings while issuing the same number of decisions. The two selected sets need not be identical.</p>
<p class="caption">Paper Table III · <a href="https://github.com/shaikhamalkawi-ux/traffic-decision-audit/blob/main/r08/results/uk_aggregate.csv">Public aggregate evidence</a>. Repeated queries are not independent observations.</p></article>
<article class="case-card"><h3>Denmark · Aarhus CityPulse</h3><p class="case-lead"><strong>{pd:.1f}% lower loss</strong><span>Less accurate forecast, better decision outcome</span></p>
<p>Compare two neural forecasts with the same minimax policy on {dk[0][1]:,} common eligible queries (one seed).</p>
{table(dk,True)}
<p><strong>What to choose:</strong> between these two models, STAEformer gives fewer missed low-speed alerts but more false warnings. At the stated 5:1 cost, its total loss is lower, even with a larger forecast error.</p>
<p><button id="explore-aarhus" type="button">Explore all nine Aarhus models</button></p>
<p class="caption">Paper Section VI · Public R10 aggregate records. This is a pairwise comparison, not a claim that STAEformer is the overall winner.</p></article>
</div>
<p class="caption">Loss units = 5 × missed alerts + false alerts. Lower is better at matched release counts. The low-speed event is a normalized threshold proxy, not a crash outcome. These are retrospective comparisons, not operational safety guarantees.</p>
<p><a href="tdr-bench.html">Try TDR-Bench with your own CSV forecasts</a></p></section>'''

def main():
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true");a=p.parse_args()
    old=PAGE.read_text()
    assert old.count(START)==old.count(END)==1
    new=old[:old.index(START)]+START+"\n"+markup()+"\n"+old[old.index(END):]
    if a.check: assert old==new, "Worked example HTML differs from public aggregates"
    else: PAGE.write_text(new)
    print("PASS: UK and Aarhus exact counts, 5:1 cost arithmetic, matched releases, 9.1% and 13.5% reductions, Aarhus ranking reversal.")
if __name__=="__main__":main()
