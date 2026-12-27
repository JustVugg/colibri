"""SVG code-block previews in ui/index.html (sanitizer, highlighter, markdown detection).

The page has no build step and no JS test runner. The pure SVG functions live between the
`svg preview core` markers in index.html, so this test extracts them plus `md()` and runs them
with Node (skipped when Node is not installed). No DOM, browser, model or network is needed.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"
CORE_START = "/* ===== svg preview core"
CORE_END = "/* ===== end svg preview core ===== */"

SAMPLE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 150">
  <rect width="300" height="150" rx="15" fill="#2563eb"/>
  <circle cx="150" cy="75" r="40" fill="#facc15"/>
</svg>"""

FEATURES = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 200 100">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#00f"/></linearGradient>
    <radialGradient id="rg" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#fff"/></radialGradient>
  </defs>
  <rect x="5" y="5" width="180" height="80" fill="url(#g)" transform="rotate(2 100 50)"/>
  <path d="M10 80 C 40 10, 80 10, 110 80 Z" fill="url('#rg')" stroke="#000" stroke-width="2"/>
  <circle cx="150" cy="40" r="20" fill="#0f0"/>
  <text x="20" y="95" font-family="sans-serif" font-size="12" text-anchor="middle">Hello <tspan fill="#f0f">SVG</tspan></text>
  <use xlink:href="#g"/>
  <clipPath id="c"><rect width="10" height="10"/></clipPath>
  <g clip-path="url(#c)" style="fill:#abc;stroke-width:2"><rect width="5" height="5"/></g>
</svg>"""


def page_html():
    return PAGE.read_text(encoding="utf-8")


def core_js():
    html = page_html()
    start = html.index(CORE_START)
    end = html.index(CORE_END, start)
    return html[start:end]


def md_js():
    html = page_html()
    start = html.index("function md(text,artifacts){")
    end = html.index("\nfunction mdSegs", start)
    return html[start:end]


def node_available():
    return shutil.which("node")


def node_run(cases, with_md=False):
    node = node_available()
    if not node:
        raise unittest.SkipTest("node is not installed")
    harness = r"""
const fs = require('fs');
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;')}
function tr(s){return s}
""" + core_js() + "\n"
    if with_md:
        harness += "function mdBlock(s){return '<p>'+esc(s)+'</p>'}\n" + md_js() + "\n"
    harness += r"""
function plain(h){return String(h).replace(/<[^>]*>/g,'').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&quot;/g,'"').replace(/&#39;/g,"'").replace(/&amp;/g,'&');}
const input = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = {};
for (const c of input) {
  if (c.fn === 'sanitize') out[c.id] = svgSanitize(c.src);
  else if (c.fn === 'preview') out[c.id] = svgPreviewHTML(c.src);
  else if (c.fn === 'block') out[c.id] = svgBlockHTML(c.src);
  else if (c.fn === 'highlight') out[c.id] = { html: svgHighlight(c.src), text: plain(svgHighlight(c.src)) };
  else if (c.fn === 'md') out[c.id] = md(c.src, []);
  else if (c.fn === 'blocktext') {
    const h = svgBlockHTML(c.src), m = /<code class="svgcode">([\s\S]*?)<\/code>/.exec(h);
    out[c.id] = { block: h, text: m ? plain(m[1]) : null };
  }
}
process.stdout.write(JSON.stringify(out));
"""
    tmp = tempfile.mkdtemp()
    try:
        js = os.path.join(tmp, "harness.js")
        payload = os.path.join(tmp, "cases.json")
        Path(js).write_text(harness, encoding="utf-8")
        Path(payload).write_text(json.dumps(cases), encoding="utf-8")
        proc = subprocess.run([node, js, payload], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise AssertionError("node failed: " + proc.stderr[-2000:])
        return json.loads(proc.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class SvgSanitizerTest(unittest.TestCase):
    def test_valid_svg_renders_preview_and_preserves_source(self):
        out = node_run([{"id": "s", "fn": "sanitize", "src": SAMPLE},
                        {"id": "p", "fn": "preview", "src": SAMPLE},
                        {"id": "b", "fn": "blocktext", "src": SAMPLE}])
        s = out["s"]
        self.assertTrue(s["ok"], s)
        self.assertEqual(s["error"], "")
        self.assertFalse(s["removed"])
        for needle in ('<svg xmlns="http://www.w3.org/2000/svg"', 'viewBox="0 0 300 150"',
                       '<rect width="300" height="150" rx="15" fill="#2563eb"',
                       '<circle cx="150" cy="75" r="40" fill="#facc15"'):
            self.assertIn(needle, s["svg"])
        preview = out["p"]
        self.assertIn('<details class="svgprev" open>', preview)
        self.assertIn('<img src="data:image/svg+xml;charset=utf-8,', preview)
        self.assertIn('referrerpolicy="no-referrer"', preview)
        self.assertNotIn("svginvalid", preview)
        self.assertNotIn("<script", preview.lower())
        block = out["b"]
        for needle in ('class="codeblock svgblock"', "data-svgblock", "data-copycode",
                       "data-svgexpand", 'class="svgcode"', "tok-tag", 'class="svgprev"'):
            self.assertIn(needle, block["block"])
        self.assertEqual(block["text"], SAMPLE, "the copyable source must be exact")

    def test_standard_svg_features_are_kept(self):
        out = node_run([{"id": "s", "fn": "sanitize", "src": FEATURES},
                        {"id": "p", "fn": "preview", "src": FEATURES}])
        s = out["s"]
        self.assertTrue(s["ok"], s)
        for needle in ('<linearGradient id="g"', '<radialGradient id="rg"', '<path d="M10 80',
                       'fill="url(#g)"', "fill=\"url('#rg')\"", 'transform="rotate(2 100 50)"',
                       '<text x="20" y="95"', '<tspan fill="#f0f">SVG</tspan>',
                       '<use xlink:href="#g"', '<clipPath id="c"', 'clip-path="url(#c)"',
                       'style="fill:#abc;stroke-width:2"', 'xmlns:xlink="http://www.w3.org/1999/xlink"'):
            self.assertIn(needle, s["svg"])
        self.assertFalse(s["removed"], s)
        self.assertIn("data:image/svg+xml", out["p"])

    def test_malformed_svg_does_not_break_the_message(self):
        bad = ["", "   ", "<svg><rect></svg>", "<svg><rect></g></svg>", "<div><path/></div>",
               "<svg></svg><svg></svg>", "<!DOCTYPE svg [<!ENTITY x 'y'>]><svg/>",
               "<svg><path d='M0 0'/></svg><extra>", "<svg><rect width='10'",
               "<svg><path d='M0 0'/><![CDATA[ x </svg>", "<svg><g><g></svg>",
               "<svg><rect style='fill:red'/></svg> trailing text"]
        out = node_run([{"id": "s%d" % i, "fn": "sanitize", "src": src} for i, src in enumerate(bad)]
                       + [{"id": "p%d" % i, "fn": "preview", "src": src} for i, src in enumerate(bad)]
                       + [{"id": "b", "fn": "blocktext", "src": bad[2]}])
        for i, src in enumerate(bad):
            with self.subTest(src=src):
                s = out["s%d" % i]
                self.assertFalse(s["ok"])
                self.assertTrue(s["error"])
                self.assertEqual(s["svg"], "")
                p = out["p%d" % i]
                self.assertIn("svginvalid", p)
                self.assertNotIn("<img", p)
        block = out["b"]
        self.assertIn("data-copycode", block["block"])
        self.assertEqual(block["text"], bad[2], "invalid SVG source is still shown exactly")

    def test_malicious_svg_is_sanitized(self):
        cases = [
            ('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><rect width="10" height="10"/></svg>',
             ["script", "alert(1)"], ["<rect", 'width="10"']),
            ('<svg onload="alert(1)" onclick="x"><circle cx="5" cy="5" r="2" onmouseover="alert(2)" ONERROR="x"/></svg>',
             ["onload", "onclick", "onmouseover", "onerror"], ["<circle", 'r="2"']),
            ('<svg><foreignObject><div xmlns="http://www.w3.org/1999/xhtml"><script>alert(1)</script></div></foreignObject><text>ok</text></svg>',
             ["foreignobject", "<div", "alert(1)"], ["<text>ok</text>"]),
            ('<svg><a xlink:href="javascript:alert(1)"><rect/></a><use href="http://evil.example/x.svg#a"/><image href="https://evil.example/x.png"/></svg>',
             ["javascript:", "evil.example", "<a ", "<image", "<script"], ["<svg"]),
            ('<svg><style>@import url(https://evil.example/x.css);</style><rect style="fill:url(https://evil.example/x);background:url(javascript:alert(1))" width="10"/></svg>',
             ["evil.example", "javascript:", "@import", "<style"], ["<rect", 'width="10"']),
            ('<svg><rect fill="url(https://evil.example/x)" stroke="url(#ok)" style="fill:red;stroke-width:2"/></svg>',
             ["evil.example"], ['stroke="url(#ok)"', 'style="fill:red;stroke-width:2"']),
            ('<svg><set attributeName="href" to="javascript:alert(1)"/><animate attributeName="x" values="0;10"/><rect/></svg>',
             ["javascript:", "<set", "<animate"], ["<rect"]),
            ('<svg><use xlink:href="data:image/svg+xml;base64,PHN2Zz48c2NyaXB0PjE8L3NjcmlwdD48L3N2Zz4="/></svg>',
             ["data:", "xlink:href"], ["<svg"]),
            ('<svg><rect onclick="&#106;avascript:alert(1)" width="10"/></svg>',
             ["onclick", "javascript:"], ["<rect", 'width="10"']),
            ('<svg><feImage href="https://evil.example/a.png"/><filter id="f"><feGaussianBlur stdDeviation="2"/></filter><rect filter="url(#f)"/></svg>',
             ["feimage", "evil.example"], ['<filter id="f"', '<feGaussianBlur stdDeviation="2"', 'filter="url(#f)"']),
            ('<svg><style><![CDATA[ body { background: url(https://evil.example) } ]]></style><rect/></svg>',
             ["evil.example", "<style"], ["<rect"]),
            ('<svg><script/><rect width="5" height="5"/></svg>', ["script"], ["<rect"]),
            ('<svg><rect style="fill:expression(alert(1));behavior:url(x.htc);-moz-binding:url(x)" width="5"/></svg>',
             ["expression", "behavior", "-moz-binding"], ["<rect", 'width="5"']),
        ]
        cases_in = [{"id": "s%d" % i, "fn": "sanitize", "src": c[0]} for i, c in enumerate(cases)]
        cases_in += [{"id": "p%d" % i, "fn": "preview", "src": c[0]} for i, c in enumerate(cases)]
        out = node_run(cases_in)
        for i, (src, forbidden, expected) in enumerate(cases):
            with self.subTest(src=src[:70]):
                s = out["s%d" % i]
                self.assertTrue(s["ok"], s)
                self.assertTrue(s["removed"], "removing unsafe parts must be reported")
                low = s["svg"].lower()
                for bad in forbidden:
                    self.assertNotIn(bad.lower(), low, "%r survived in %s" % (bad, s["svg"]))
                for good in expected:
                    self.assertIn(good, s["svg"])
                self.assertNotIn("<script", out["p%d" % i].lower())

    def test_template_literal_name_and_wrong_namespace(self):
        src = '<svg xmlns="http://evil.example/ns"><rect width="2" height="2"/></svg>'
        out = node_run([{"id": "s", "fn": "sanitize", "src": src}])
        s = out["s"]
        self.assertTrue(s["ok"], s)
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', s["svg"])
        self.assertNotIn("evil.example", s["svg"])
        self.assertTrue(s["removed"])

    def test_svg_too_large_is_rejected(self):
        big = "<svg>" + "<rect/>" * 40000 + "</svg>"
        out = node_run([{"id": "s", "fn": "sanitize", "src": big}])
        self.assertFalse(out["s"]["ok"])
        self.assertTrue(out["s"]["error"])


class SvgHighlightTest(unittest.TestCase):
    def test_source_is_preserved_exactly_and_highlighted(self):
        sources = [SAMPLE, FEATURES,
                   '<!-- a comment --><svg><rect fill="a > b" data-x=\'q"q\'/></svg>',
                   '<svg>\n  <text>a &amp; b &lt; c</text>\n  <path d="M0 0"/>\n</svg>\n',
                   '<svg><![CDATA[ x < y ]]></svg>',
                   'plain < text and <notatag\n<svg><rect/></svg>',
                   '<svg><rect onclick="alert(1)"/></svg>']
        out = node_run([{"id": str(i), "fn": "highlight", "src": s} for i, s in enumerate(sources)])
        for i, src in enumerate(sources):
            with self.subTest(src=src[:60]):
                self.assertEqual(out[str(i)]["text"], src)
                self.assertIn("tok-", out[str(i)]["html"])
        self.assertIn("tok-comment", out["2"]["html"])
        self.assertIn("tok-attr", out["0"]["html"])
        self.assertIn("tok-val", out["0"]["html"])
        self.assertIn('<span class="tok-punct">&lt;/</span><span class="tok-tag">svg</span>', out["0"]["html"])


class SvgMarkdownTest(unittest.TestCase):
    def test_multiple_svg_blocks_and_ordinary_code_blocks(self):
        text = ("Intro with **bold**.\n\n```svg\n" + SAMPLE + "\n```\n\nMiddle text.\n\n"
                "```svg\n" + FEATURES + "\n```\n\n"
                "```python\nprint('hi')\n```\n\n"
                "```javascript\nconst x = 1 < 2;\n```\n\n"
                "```html\n<!doctype html><p>page</p>\n```\n\nEnd.")
        out = node_run([{"id": "md", "fn": "md", "src": text}], with_md=True)
        html = out["md"]
        self.assertEqual(html.count("data-svgblock"), 2)
        self.assertEqual(html.count("data-copycode"), 5)
        self.assertEqual(html.count('<details class="svgprev" open>'), 2)
        self.assertEqual(html.count('src="data:image/svg+xml;charset=utf-8,'), 2)
        self.assertIn("Intro with **bold**.", html)
        self.assertIn("Middle text.", html)
        self.assertIn("End.", html)
        # ordinary blocks are exactly the old codeblock shape and are not touched
        self.assertIn('<div class="codeblock"><div class="codehead"><span>python</span><button class="sbtn sbtn--xs" data-copycode>Copia</button></div><pre><code>print(&#39;hi&#39;)\n</code></pre></div>', html)
        self.assertIn('<span>javascript</span>', html)
        self.assertIn("const x = 1 &lt; 2;", html)
        self.assertIn('<span>html</span>', html)
        self.assertNotIn("q$", html)
        self.assertNotIn("<script", html.lower())

    def test_streamed_svg_block_goes_from_invalid_notice_to_preview(self):
        partial = "Here:\n\n```svg\n<svg viewBox=\"0 0 10 10\"><rect width=\"10\""
        out = node_run([{"id": "p", "fn": "md", "src": partial},
                        {"id": "pv", "fn": "preview", "src": partial}], with_md=True)
        self.assertIn("data-svgblock", out["p"])
        self.assertIn("svginvalid", out["p"])
        self.assertNotIn("<img", out["p"])
        full = "Here:\n\n```svg\n" + SAMPLE + "\n```"
        out = node_run([{"id": "f", "fn": "md", "src": full}], with_md=True)
        self.assertIn('src="data:image/svg+xml;charset=utf-8,', out["f"])
        self.assertNotIn("svginvalid", out["f"])

    def test_malicious_block_renders_preview_without_unsafe_content(self):
        bad = '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><rect width="10" height="10" onclick="x"/></svg>'
        out = node_run([{"id": "m", "fn": "md", "src": "```svg\n" + bad + "\n```"}], with_md=True)
        html = out["m"]
        self.assertIn("data-svgblock", html)
        self.assertIn('src="data:image/svg+xml;charset=utf-8,', html)
        self.assertIn("contenuto non sicuro rimosso", html)
        # the displayed source may show the original text, but no live script/handler is in the page
        self.assertNotIn("<script>alert", html)
        self.assertNotIn("onclick=\"x\"", html.split('class="svgcode"')[0])


class SvgPageStaticTest(unittest.TestCase):
    def test_page_script_parses_and_has_svg_markers(self):
        if not node_available():
            self.skipTest("node is not installed")
        html = page_html()
        scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
        self.assertTrue(scripts)
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "page.js")
            Path(path).write_text(scripts[-1], encoding="utf-8")
            out = subprocess.run([Path(shutil.which("node")), "--check", path], capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for needle in ("svg preview core", "function svgSanitize", "function svgHighlight",
                       "function svgBlockHTML", "lang==='svg'?svgBlockHTML(code)", "data-svgexpand"):
            self.assertIn(needle, html)

    def test_theme_aware_preview_css_and_copy_handler(self):
        html = page_html()
        for css in (".codeblock.svgblock", ".svgprev", ".svgcanvas", ".svginvalid", ".svgcode .tok-tag",
                    "background:var(--surface-2)", "color:var(--ink-muted)"):
            self.assertIn(css, html)
        self.assertIn("--surface-2:#f1f1ef", html)     # light theme
        self.assertIn("--surface-2:#222222", html)     # dark theme
        self.assertIn("cc.closest('.codeblock').querySelector('code').textContent", html)
        self.assertIn("data-svgexpand", html)
        self.assertIn('"Anteprima SVG": "SVG preview"', html)
        self.assertIn('"Espandi": "Expand"', html)

    def test_original_svg_file_is_not_changed_by_preview(self):
        # the sanitized SVG goes through a data URL in an <img>, never injected as HTML
        out = node_run([{"id": "b", "fn": "blocktext", "src": SAMPLE}])
        block = out["b"]
        self.assertIn('<img src="data:image/svg+xml;charset=utf-8,', block["block"])
        self.assertEqual(block["text"], SAMPLE)


if __name__ == "__main__":
    unittest.main()
