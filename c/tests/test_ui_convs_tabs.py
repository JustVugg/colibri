"""ui/index.html, #3432: two tabs each kept their own list of conversations, and a save in
one wrote its whole list over the other's. The page's own load / save / saveConvs /
mergeConvs / goneConvs run here in node, two tabs over one storage."""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"
NODE = shutil.which("node")


def page_functions():
    """each wanted line of the page with the indented lines that carry it on (saveConvs and
    the helpers it calls when the storage is full span several)"""
    text = PAGE.read_text(encoding="utf-8").splitlines()
    want = ("const load=", "const save=", "function mergeConvs(", "function goneConvs(", "function picCount(",
            "function noPics(", "function noteLost(", "function saveConvs(")
    out, found = [], []
    for i, line in enumerate(text):
        if line.startswith(want):
            found.append(line[:20])
            out.append(line)
            for more in text[i + 1:]:
                if not more[:1].isspace():
                    break
                out.append(more)
    if len(found) != len(want):
        raise AssertionError(f"ui/index.html: expected {want}, found {found}")
    return "\n".join(out)


SCRIPT = r"""
const store = {};
const localStorage = {getItem: k => k in store ? store[k] : null, setItem: (k, v) => { store[k] = String(v) }};
let clock = 1000; Date.now = () => ++clock;
function tab() {
  // each tab: the page's functions over its own CONVS and cur, one shared localStorage
  return new Function('localStorage', `${FUNCS}
    let CONVS = mergeConvs([], load('colibri.local.convs'), goneConvs()), cur = null;
    return {
      chat(id, text) { cur = CONVS.find(c => c.id === id) || {id, title: id, t: Date.now(), messages: []};
        if (!CONVS.includes(cur)) CONVS.unshift(cur); cur.messages.push(text); saveConvs(); },
      del(id) { const g = goneConvs(); g[id] = Date.now(); save('colibri.local.convs.gone', g);
        CONVS = CONVS.filter(c => c.id !== id); saveConvs(); if (cur && cur.id === id) cur = null; },
      save() { saveConvs(); },
    };`)(localStorage);
}
const a = tab(), b = tab();
a.chat('A', 'hello from A');
b.chat('B', 'hello from B');            // B loaded before A's chat: its list is older
const afterB = JSON.parse(store['colibri.local.convs']).map(c => c.id).sort();
a.chat('A', 'more from A');
b.del('A');                             // B deletes A's conversation
a.chat('C', 'A works on another one'); // A's stale copy (changed before the deletion) must not come back
const afterDel = JSON.parse(store['colibri.local.convs']).map(c => c.id).sort();
a.chat('A', 'A again');                 // a new conversation under that id, after the deletion, stays
const again = JSON.parse(store['colibri.local.convs']).map(c => c.id).sort();
console.log(JSON.stringify({afterB, afterDel, again}));
"""


@unittest.skipIf(NODE is None, "needs node")
class TwoTabs(unittest.TestCase):
    def test_a_save_in_one_tab_keeps_the_other_tabs_conversations(self):
        script = SCRIPT.replace("${FUNCS}", page_functions().replace("\\", "\\\\").replace("`", "\\`").replace("${", "\\${"))
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        self.assertEqual(got["afterB"], ["A", "B"])
        self.assertEqual(got["afterDel"], ["B", "C"])
        self.assertEqual(got["again"], ["A", "B", "C"])


if __name__ == "__main__":
    unittest.main()
