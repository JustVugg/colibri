"""ui/index.html: deleting the last conversation must be saved.

The sidebar's delete button filters the conversation out of `CONVS` and calls
`saveConvs()`. `saveConvs` wrote the list inside `while(list.length&&!save(...))`, the
loop that drops the oldest conversations when the browser's storage is full. With the
last conversation deleted the list is empty, the loop never ran, nothing was written,
and the deleted conversation came back from localStorage on the next page load.

The page has no JS test harness, so this reads `saveConvs` from index.html and checks
that an empty list clears the stored key before the quota loop.
"""
import re
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"
KEY = "colibri.local.convs"


def function_body(source, name):
    """the text between `function name(){` and its matching closing brace"""
    head = f"function {name}(){{"
    start = source.find(head)
    if start < 0:
        raise AssertionError(f"function {name} not found in ui/index.html")
    i = start + len(head)
    depth = 1
    while depth:
        if i >= len(source):
            raise AssertionError(f"unbalanced braces in function {name}")
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        i += 1
    return source[start + len(head):i - 1]


class SaveConvsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = PAGE.read_text(encoding="utf-8")
        cls.body = function_body(cls.page, "saveConvs")

    def test_the_delete_button_saves_through_saveConvs(self):
        handler = re.search(r"data-del\]'\);if\(d\)\{(.+?)return\}", self.page)
        self.assertIsNotNone(handler, "the sidebar's delete handler was not found")
        self.assertIn("saveConvs()", handler.group(1))

    def test_an_empty_list_clears_the_stored_conversations(self):
        clears = (f"localStorage.removeItem('{KEY}')", f"save('{KEY}',[])")
        start = self.body.find("if(!list.length)")
        self.assertNotEqual(start, -1, "saveConvs has no branch for an empty list")
        branch = self.body[start:self.body.find("return", start)]
        self.assertTrue(any(c in branch for c in clears),
                        "the empty-list branch must remove or overwrite the stored conversations")

    def test_the_empty_case_comes_before_the_quota_loop(self):
        empty = self.body.find("if(!list.length)")
        loop = self.body.find("while(list.length")
        self.assertNotEqual(loop, -1, "the quota loop is gone; update this test")
        self.assertNotEqual(empty, -1)
        self.assertLess(empty, loop, "an empty list must be handled before the quota loop, which skips it")


if __name__ == "__main__":
    unittest.main()
