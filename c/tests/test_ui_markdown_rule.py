"""ui/index.html: a thematic break (`---`, `***`, `___`) in an answer is drawn as a rule (#3409).

Models often separate the parts of an answer with a line of three or more `-`, `*` or `_`.
The chat's markdown printed it as a paragraph of dashes, and `* * *` / `- - -` as a list
item holding `* *` / `- -`. The page has no JS test harness, so this runs the page's own
markdown functions, read from index.html, under node.
"""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"


def markdown_source():
    """`esc`, `mathCut`, `mathPut`, `inline` and `mdBlock`, as index.html defines them"""
    page = PAGE.read_text(encoding="utf-8")
    esc = next(line for line in page.splitlines() if line.startswith("const esc="))
    start, end = page.index("function mathCut("), page.index("function md(text")
    return esc + "\n" + page[start:end]


def render(blocks):
    script = (
        "const texToMathML=()=>null,citeify=h=>h;\n"
        + markdown_source()
        + "\nconst blocks=JSON.parse(require('fs').readFileSync(0,'utf8'));"
        + "process.stdout.write(JSON.stringify(blocks.map(mdBlock)));\n"
    )
    out = subprocess.run(["node", "-e", script], input=json.dumps(blocks), capture_output=True,
                         text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class ThematicBreakTest(unittest.TestCase):
    def test_a_line_of_three_or_more_marks_is_a_rule(self):
        for line in ("---", "***", "___", "-----", "* * *", "- - -", "_ _ _", "  ---  "):
            with self.subTest(line=line):
                self.assertEqual(render(["one\n\n" + line + "\n\ntwo"])[0], "<p>one</p><hr><p>two</p>")

    def test_a_rule_ends_the_list_before_it(self):
        self.assertEqual(render(["- a\n- b\n***\nc"])[0], "<ul><li>a</li><li>b</li></ul><hr><p>c</p>")

    def test_what_is_not_a_rule_stays_as_it_was(self):
        out = render(["--", "- item", "--- text", "-*-", "    ---", "| a | b |\n|---|---|\n| 1 | 2 |"])
        self.assertEqual(out[0], "<p>--</p>")
        self.assertEqual(out[1], "<ul><li>item</li></ul>")
        self.assertEqual(out[2], "<p>--- text</p>")
        self.assertEqual(out[3], "<p>-*-</p>")
        self.assertEqual(out[4], "<p>    ---</p>")
        self.assertIn("<table", out[5])
        self.assertNotIn("<hr>", out[5])


if __name__ == "__main__":
    unittest.main()
