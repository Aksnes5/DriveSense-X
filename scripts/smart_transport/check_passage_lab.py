"""Optional offline browser checks for the bundled and compact signal labs."""
import argparse
from pathlib import Path

CHECK = """
() => {
  document.querySelectorAll('details').forEach(d => d.open = true);
  const verify = () => {
    if (document.body.scrollWidth > innerWidth || /NaN|undefined|Infinity/.test(document.body.innerText))
      throw Error('Bad rendering, width ' + document.body.scrollWidth);
  };
  function combinations(ids, check) {
    if (!ids.length) {
      check();
      verify();
      return 1;
    }
    let n = 0;
    const el = document.getElementById(ids[0]);
    for (const option of el.options) {
      el.value = option.value;
      el.dispatchEvent(new Event('change'));
      n += combinations(ids.slice(1), check);
    }
    return n;
  }
  const short = combinations(['profile','condition','metric'], () => {
    const count = document.getElementById('condition').value === 'main' ? 4 : 3;
    if (document.querySelectorAll('#bars .track').length !== count) throw Error('Missing control');
  });
  const long = !extra ? 0 : combinations(['longprofile'], () => {
    const weight = document.getElementById('weight');
    for (let w=0; w<=100; w++) {
      weight.value = w;
      weight.dispatchEvent(new Event('input'));
      if (!document.getElementById('score').innerText.includes('东西 '+w+'%')) throw Error('Bad weight');
      verify();
    }
    if (document.querySelectorAll('#longrows tr').length !== 6) throw Error('Missing long arm');
  });
  if (extra) {
    const tick = document.getElementById('tick');
    for (let i = 0; i < 720; i++) {
      tick.value = i;
      tick.dispatchEvent(new Event('input'));
      if (document.querySelector('#clock').textContent !== (i/2).toFixed(1)+' 秒' ||
          document.querySelectorAll('#tracks .lane').length !== 4) throw Error('Bad tick '+i);
    }
    document.querySelector('#later').click();
    if (tick.value !== '124') throw Error('Jump');
    document.querySelector('#back').click();
    if (tick.value !== '123') throw Error('Back');
    document.querySelector('#next').click();
    if (tick.value !== '124') throw Error('Next');
    document.querySelector('#jump').click();
    if (tick.value !== '117') throw Error('Reset');
  }
  verify();
  return [short, long];
}
"""


def check(bundle, captures):
    from playwright.sync_api import sync_playwright

    captures.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).resolve().parents[2] / "docs/passage_lab.html"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for file in (template, bundle):
            for width in (320, 390, 720, 1100):
                page = browser.new_page(viewport={"width": width, "height": 850}, locale="zh-CN", offline=True)
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.goto(file.resolve().as_uri())
                if errors:
                    raise RuntimeError(errors)
                if file == bundle and width == 390:
                    for key in ("replay", "data", "cost", "base"):
                        page.locator("#"+key).evaluate("e => e.scrollIntoView()")
                        page.screenshot(path=str(captures / (key+".png")))
                counts = page.evaluate(CHECK)
                if errors or counts != ([252, 4] if file == bundle else [42, 0]):
                    raise RuntimeError((errors, counts))
                print(file.name, width, counts)
                page.close()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    args = parser.parse_args()
    check(args.bundle, args.captures)
