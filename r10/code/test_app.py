from pathlib import Path
from playwright.sync_api import sync_playwright
P=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox','--disable-gpu'])
    page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True);errs=[];page.on("pageerror",lambda e:errs.append(str(e)))
    page.goto(((P/'public/docs/r10.html') if (P/'public/docs/r10.html').exists() else (P.parent/'docs/r10.html')).as_uri());page.wait_for_function("document.getElementById('rows').children.length===9")
    assert page.locator('#reversal').inner_text()=='9 / 33'
    assert page.locator('#eligible').inner_text()=='8,364'
    page.screenshot(path=str(P/'results/app_desktop.png'),full_page=True)
    page.select_option('#source','aarhus');page.wait_for_function("document.getElementById('eligible').innerText==='2,281'")
    assert page.locator('#reversal').inner_text()=='20 / 36'
    page.select_option('#mode','issue_all');page.wait_for_function("document.getElementById('reversal').innerText==='22 / 36'")
    with page.expect_download() as dl:page.click('#download')
    f=Path(dl.value.path());assert len(f.read_text().splitlines())==10
    n=page.evaluate("""async()=>{let n=0;for(const s of ['uk','pems08','aarhus']){let rows=await data(s);if(rows.length!==5400)throw Error('wrong rows');let cells=new Map();for(const r of rows){let k=r.slice(1,6).join('|');cells.set(k,(cells.get(k)||[]).concat([r]))}for(const rs of cells.values()){if(rs.length!==9)throw Error('wrong models');let x=metrics(rs);for(const v of x){if(v.cost!==v.ratio*v.fc+v.fa||v.scored_issued>v.issued)throw Error('accounting')}const t=rank(x);if(t.reversals>t.pairs)throw Error('rank');n++}}return n}""")
    assert n==1800 and not errs
    page.set_viewport_size({'width':390,'height':844});page.screenshot(path=str(P/'results/app_mobile.png'),full_page=True)
    browser.close();print('PASS: 1800 UI data cells, 16200 aggregate rows, default/alternate settings, download, zero JS page errors')
