"""ui/index.html: a text that holds a number of four digits or more is translated in every language.

`nf` writes a number the way the language does, and French groups the digits with a narrow
no-break space ("1 234"). `tr` read that as two numbers, looked for "{0} {1} caratteri", did not find
it, and the French page showed the Italian text. The page has no JS test harness, so this runs its
own translation code, read from index.html, under node.
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"


def translate(lang, numbers, texts=()):
    """The page's `tr` on "<number as the page writes it> caratteri" and on each of `texts`."""
    page = PAGE.read_text(encoding="utf-8")
    code = page[page.index("const LANGS="):page.index("const I18N_SKIP=")]
    nf = next(line for line in page.splitlines() if line.startswith("const nf="))
    script = (
        "const window={},location={search:''},[lang,numbers,texts]=JSON.parse(require('fs').readFileSync(0,'utf8')),ST={lang};\n"
        + code + "\n" + nf
        + "\nprocess.stdout.write(JSON.stringify([numbers.map(n=>[nf(n),tr(nf(n)+' caratteri')]),texts.map(tr)]));\n"
    )
    # a file, not `node -e`: one argument holds at most 128 KiB on Linux, and the page's translations are more
    with tempfile.TemporaryDirectory() as d:
        js = Path(d) / "tr.js"
        js.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(js)], input=json.dumps([lang, numbers, list(texts)]), capture_output=True,
                             text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class TranslateNumbersTest(unittest.TestCase):
    WORD = {"en": " characters", "fr": " caractères", "de": " Zeichen", "pt-BR": " caracteres", "id": " karakter",
            "zh-CN": " 个字符", "zh-TW": " 個字元"}

    def test_a_large_number_leaves_the_text_translated(self):
        for lang, word in self.WORD.items():
            for written, text in translate(lang, [7, 999, 1234, 56789, 1234567])[0]:
                with self.subTest(lang=lang, number=written):
                    self.assertEqual(text, written + word)

    def test_two_numbers_side_by_side_stay_two(self):
        # a plain space, or a group that is not three digits, does not join them
        for text in ("12 345 caratteri", "12\u202f34 caratteri"):
            with self.subTest(text=text):
                self.assertEqual(translate("fr", [], [text])[1], [text])


if __name__ == "__main__":
    unittest.main()
