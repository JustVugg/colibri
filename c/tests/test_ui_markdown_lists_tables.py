"""ui/index.html: a numbered list keeps its numbers, and `\\|` stays inside a table cell.

A blank line, a nested list, a wrapped line or a code block between two steps ends the list, and
every `<ol>` after it started again at 1. A pipe escaped as `\\|` split its cell in two, so the
row had more cells than the header. Runs the page's own markdown functions under node, as
test_ui_markdown_rule does.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"


def render(blocks):
    """each block through `md`, as index.html defines it"""
    page = PAGE.read_text(encoding="utf-8")
    esc = next(line for line in page.splitlines() if line.startswith("const esc="))
    start, end = page.index("function mathCut("), page.index("function mdSegs(")
    script = (
        "const texToMathML=()=>null,citeify=h=>h,tr=s=>s;\n" + esc + "\n" + page[start:end]
        + "\nconst blocks=JSON.parse(require('fs').readFileSync(0,'utf8'));"
        + "process.stdout.write(JSON.stringify(blocks.map(b=>md(b))));\n"
    )
    out = subprocess.run(["node", "-e", script], input=json.dumps(blocks), capture_output=True,
                         text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def row(line):
    """the cells of `line` as the body row of a table"""
    html = render(["| h | h |\n|---|---|\n" + line])[0]
    return re.findall(r"<td>(.*?)</td>", html)


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class OrderedListTest(unittest.TestCase):
    def test_a_blank_line_between_items_keeps_the_numbers(self):
        self.assertEqual(render(["1. a\n\n2. b\n\n3. c"])[0],
                         '<ol><li>a</li></ol><ol start="2"><li>b</li></ol><ol start="3"><li>c</li></ol>')

    def test_what_stands_between_two_items_keeps_the_numbers(self):
        for between in ("   - x\n   - y", "   more", "\n```sh\nmake\n```\n", "---"):
            with self.subTest(between=between):
                out = render(["1. a\n" + between + "\n2. b\n3. c"])[0]
                self.assertTrue(out.startswith("<ol><li>a</li></ol>"), out)
                self.assertTrue(out.endswith('<ol start="2"><li>b</li><li>c</li></ol>'), out)

    def test_a_list_starts_at_its_first_number(self):
        out = render(["1. a\n2. b", "3) c\n4) d", "0. z", "01. a"])
        self.assertEqual(out[0], "<ol><li>a</li><li>b</li></ol>")
        self.assertEqual(out[1], '<ol start="3"><li>c</li><li>d</li></ol>')
        self.assertEqual(out[2], '<ol start="0"><li>z</li></ol>')
        self.assertEqual(out[3], "<ol><li>a</li></ol>")


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class TableCellTest(unittest.TestCase):
    def test_an_escaped_pipe_is_text(self):
        self.assertEqual(row(r"| a \| b | or |"), ["a | b", "or"])
        self.assertEqual(row(r"| `a \| b` | or |"), ['<code class="inl">a | b</code>', "or"])
        self.assertEqual(row(r"| a | b \|"), ["a", "b |"])

    def test_a_pipe_after_an_even_run_of_backslashes_ends_the_cell(self):
        self.assertEqual(row(r"| C:\foo\\| b |"), ["C:\\foo\\", "b"])
        self.assertEqual(row(r"| a | b \\|"), ["a", "b \\"])

    def test_other_rows_stay_as_they_were(self):
        self.assertEqual(row("| a | b |"), ["a", "b"])
        self.assertEqual(row("| a |  |"), ["a", ""])
        self.assertEqual(row("|  | b |"), ["", "b"])
        self.assertEqual(row(r"| C:\\foo | \d+ |"), [r"C:\\foo", r"\d+"])
        self.assertEqual(row("| --verbose | more |"), ["--verbose", "more"])


if __name__ == "__main__":
    unittest.main()
