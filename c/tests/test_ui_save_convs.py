"""ui/index.html: deleted conversations must not come back from localStorage.

`saveConvs()` writes `CONVS` inside `while(list.length&&!save(...))`, the loop that drops
the oldest conversations when the browser's storage is full. Two ways end with nothing
written and the previous value still stored, so deleted conversations come back on the
next load:

- the last conversation is deleted: the list is empty and the loop never runs;
- the storage is full: the loop shrinks the list to nothing (`Math.floor(1*.7)` is 0),
  for example when the newest conversation alone holds more pictures than fit.

Clearing the key in the second case would also drop every older conversation that is
still stored (the newest one comes first, and conversations keep their pictures as data
URLs). So when nothing new fits, the stored list keeps only the conversations still in
`CONVS`, and the key is removed when none are left.

The page has no JS test harness. The static checks read `saveConvs` from index.html; the
behaviour checks run that same source under node against a localStorage with a quota,
and are skipped where node is not installed.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"
KEY = "colibri.local.convs"


def function_source(source, name):
    """`function name(){...}` up to its matching closing brace"""
    head = re.search(rf"function\s+{name}\s*\(\s*\)\s*\{{", source)
    if head is None:
        raise AssertionError(f"function {name} not found in ui/index.html")
    start, i = head.start(), head.end()
    depth = 1
    while depth:
        if i >= len(source):
            raise AssertionError(f"unbalanced braces in function {name}")
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        i += 1
    return source[start:i]


# localStorage with a quota counted in characters of keys and values, as browsers do;
# replacing a key counts only the new value. `broken` makes every call throw, as a
# browser with storage disabled does.
HARNESS = r"""
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const store = new Map(Object.entries(input.stored));
const used = () => [...store].reduce((n, [k, v]) => n + k.length + v.length, 0);
const localStorage = {
  getItem(k) { if (input.broken) throw new Error('denied'); return store.has(k) ? store.get(k) : null; },
  setItem(k, v) {
    if (input.broken) throw new Error('denied');
    v = String(v);
    const after = used() - (store.has(k) ? k.length + store.get(k).length : 0) + k.length + v.length;
    if (after > input.quota) throw new Error('QuotaExceededError');
    store.set(k, v);
  },
  removeItem(k) { if (input.broken) throw new Error('denied'); store.delete(k); },
};
let CONVS = input.convs;
if (input.raw !== null) store.set(input.key, input.raw);
SAVE_HELPER
SAVE_CONVS
let threw = null;
try { saveConvs(); } catch (e) { threw = String(e); }
process.stdout.write(JSON.stringify({ stored: Object.fromEntries(store), threw }));
"""


def conv(i, size=10):
    return {"id": f"c{i}", "title": f"chat {i}", "t": i, "messages": [{"role": "user", "content": "x" * size}]}


class SaveConvsSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = PAGE.read_text(encoding="utf-8")
        cls.fn = function_source(cls.page, "saveConvs")

    def test_the_delete_button_saves_through_saveConvs(self):
        handler = re.search(r"data-del\]'\);if\(d\)\{(.+?)return\}", self.page)
        self.assertIsNotNone(handler, "the sidebar's delete handler was not found")
        body = handler.group(1)
        removed = re.search(r"CONVS\s*=\s*CONVS\.filter\(", body)
        saved = body.find("saveConvs()")
        self.assertIsNotNone(removed, "the delete handler no longer filters CONVS")
        self.assertNotEqual(saved, -1, "the delete handler no longer calls saveConvs()")
        self.assertLess(removed.start(), saved, "the handler must save after it removes the conversation")

    def test_an_empty_list_is_handled_after_the_quota_loop(self):
        loop = re.search(r"while\s*\(\s*list\.length", self.fn)
        self.assertIsNotNone(loop, "the quota loop is gone; update this test")
        self.assertNotIn("return", self.fn[:loop.start()],
                         "saveConvs must not return before the loop: an empty list still has to be written")
        clear = re.search(r"localStorage\.removeItem\(\s*['\"]" + re.escape(KEY), self.fn)
        self.assertIsNotNone(clear, "saveConvs never removes the stored conversations")
        self.assertGreater(clear.start(), loop.start(),
                           "the key must be handled after the loop, which can also shrink the list to nothing")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class SaveConvsBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = PAGE.read_text(encoding="utf-8")
        helpers = []
        for name in ("load", "save"):
            m = re.search(rf"^const\s+{name}\s*=\s*\(?\s*k\b.*$", page, re.M)
            if m is None:
                raise AssertionError(f"the {name}() helper was not found in ui/index.html")
            helpers.append(m.group(0))
        cls.script = (HARNESS.replace("SAVE_HELPER", "\n".join(helpers))
                      .replace("SAVE_CONVS", function_source(page, "saveConvs")))

    def run_save(self, convs, stored=None, quota=10**7, broken=False, raw=None):
        stored = {KEY: json.dumps(stored)} if stored is not None else {}
        payload = json.dumps({"convs": convs, "stored": stored, "quota": quota, "broken": broken,
                              "key": KEY, "raw": raw})
        out = subprocess.run(["node", "-e", self.script], input=payload, capture_output=True,
                             text=True, encoding="utf-8", timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        result = json.loads(out.stdout)
        self.assertIsNone(result["threw"], "saveConvs must not throw")
        value = result["stored"].get(KEY)
        return None if value is None else json.loads(value)

    def test_saves_the_list(self):
        convs = [conv(1), conv(2)]
        self.assertEqual(self.run_save(convs, stored=[conv(1)]), convs)

    def test_deleting_the_last_conversation_clears_the_key(self):
        self.assertIsNone(self.run_save([], stored=[conv(1)]))

    def test_deleting_one_of_two_keeps_the_other(self):
        self.assertEqual(self.run_save([conv(2)], stored=[conv(1), conv(2)]), [conv(2)])

    # The newest conversation is too large to store (quota 3000, it alone is ~5000).

    def test_too_large_newest_keeps_the_older_stored_conversations(self):
        older = [conv(1), conv(2)]
        self.assertEqual(self.run_save([conv("new", size=5000)] + older, stored=older, quota=3000), older)

    def test_too_large_newest_still_drops_a_deleted_conversation(self):
        older = [conv(1), conv(2)]
        stored = older + [conv("deleted")]
        self.assertEqual(self.run_save([conv("new", size=5000)] + older, stored=stored, quota=3000), older)

    def test_too_large_only_conversation_keeps_its_stored_copy(self):
        self.assertEqual(self.run_save([conv(1, size=5000)], stored=[conv(1)], quota=3000), [conv(1)])

    def test_too_large_only_conversation_clears_a_deleted_one(self):
        self.assertIsNone(self.run_save([conv("new", size=5000)], stored=[conv("deleted")], quota=3000))

    def test_too_large_with_an_unreadable_stored_value_clears_it(self):
        for raw in ("{not json", '{"a":1}', "[1,null]"):
            with self.subTest(raw=raw):
                self.assertIsNone(self.run_save([conv("new", size=5000)], raw=raw, quota=3000))

    def test_a_full_storage_keeps_the_newest_conversations_that_fit(self):
        # each conversation is ~400 characters: 10 and 7 do not fit in 2500, 4 do (10 -> 7 -> 4)
        convs = [conv(i, size=300) for i in range(10)]
        self.assertEqual(self.run_save(convs, stored=[conv(99)], quota=2500), convs[:4])

    def test_keeps_at_most_100(self):
        convs = [conv(i, size=1) for i in range(130)]
        self.assertEqual(self.run_save(convs), convs[:100])

    def test_storage_that_throws_does_not_break_the_page(self):
        self.run_save([], broken=True)
        self.run_save([conv(1)], broken=True)


if __name__ == "__main__":
    unittest.main()
