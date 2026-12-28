"""Optional browser smoke check. Uses a local Playwright/Chromium installation, offline."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

D = Path(__file__).resolve().parent


def check(browser):
    page = browser.new_page(viewport={"width":1280,"height":840})
    page.set_default_timeout(3500)
    issues = []
    page.on("pageerror", lambda e: issues.append(str(e)))
    page.on("console", lambda m: issues.append(m.text) if m.type == "error" else None)
    page.on("request", lambda r: issues.append(r.url) if not r.url.startswith("file:") else None)
    page.context.set_offline(True)
    page.goto((D/"index.html").as_uri())
    data = json.loads((D/"data.json").read_bytes())

    def tab(key):
        page.locator("nav a[href='#"+key+"']").click()
        page.locator("nav a.active[href='#"+key+"']").wait_for()

    def click(which, value=""):
        page.locator(f'[data-do="{which}"][data-v="{value}"]').first.click()

    def slide(key, value):
        page.locator("#"+key).evaluate(
            "(el,v)=>{el.value=v; el.dispatchEvent(new Event('input',{bubbles:true}))}",value)

    def visible(s):
        assert s in page.locator("#app").inner_text(), (s, page.locator("h1").inner_text())

    def clean():
        text = page.locator('#app').inner_text()
        assert 'undefined' not in text and 'NaN' not in text
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), text[:50]
        assert not issues, issues

    visible("0.1015")
    visible("取证 +0.2086")
    visible("通行 +0.4667")
    visible("成本 −0.5738")
    for n, record in enumerate(data['mars']):
        slide("progress",n)
        visible("第 "+str(record["start"]))
        assert page.locator(".menu .entry").count() == len(record['menu'])
        clean()
    click("jump",18)
    visible("0.1067")
    click("phase",1)
    visible("坐标 -13, 11")
    page.keyboard.press("ArrowRight")
    visible("照料优先")
    click("play")
    page.locator('.scene h3',has_text='171').wait_for(timeout=6000)
    page.keyboard.press("Escape")
    assert page.evaluate("timer===null")
    tab("logic")
    visible('0.1015')
    visible('0.1067')
    slide('budget',8)
    slide('seen',4)
    slide('local',0)
    visible('不可选')
    visible('0.1837')
    visible('0.0332')
    click("graph")
    visible('不可选')
    assert page.locator(".diagram svg").count()==1
    click("reset")
    visible("0.1015")
    tab("crafter")
    for j,expected in enumerate(["木镐增加","木镐未增加","附近无工作台"]):
        click("jump",j)
        visible(expected)
        clean()
    tab("alf")
    for j, trial in enumerate(data['alf']):
        click("trial",j)
        for arm,r in trial["arms"].items():
            click("arm",arm)
            slide("progress",len(r["commands"]))
            visible("放置成功" if r["ok"] else "60 步超时")
            visible(r["commands"][-1])
            clean()
    tab("wood")
    for j,pair in enumerate(data["wood"]):
        slide("progress",j)
        for r in pair:
            visible(f'第 {int(r["step"]):,} 步')
        clean()
    tab("advice")
    for arm, expected in {"full":(132,20,10,528),"wood":(120,16,6,432),"other":(124,16,8,432),
                          "memory":(156,32,16,928),"no_reuse":(108,8,4,224)}.items():
        click("history",arm)
        count,early,late,total=expected
        assert page.locator(".dots button").count()==576
        assert page.locator(".dots .empty").count()==576-count
        assert page.locator(".dots .early").count()==early
        assert page.locator(".dots .pass").count()==late
        visible(f"总节省 {total} 步")
        click("sample","pass")
        visible("最后一轮才合格")
        click("sample","empty")
        visible("继续自己的搜索顺序")
        clean()
    click("history","full")
    click("cell","2-0")
    visible("这组配对省 32 步")
    for width in [360,390,768,1024,1440]:
        page.set_viewport_size({"width":width,"height":812})
        for key in ["logic","mars","crafter","alf","wood","advice"]:
            tab(key)
            clean()
    print("PASS · 6 pages, 5 widths, 25 decisions, 3 probes, 32 ALF runs, 7 event pairs, 5 × 576 transfers")
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        b = p.chromium.launch()
        check(b)
        b.close()
