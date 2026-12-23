"""ui/index.html: what `saveConvs()` keeps in localStorage, and what it says when it cannot.

The browser keeps a few MB for `colibri.local.convs`, and pictures (photos for a vision
model, scanned PDF pages, drawn images) are stored as data URLs, so a single conversation
can fill it. When the list does not fit, `saveConvs()` loses as little as it can:

- first the pictures, one at a time, the oldest first: the oldest conversation's, the open
  one's last; the stored message keeps a count the thread renders as placeholders;
- then whole conversations, oldest first, never the open one;
- the fewest of these steps that fit is found by trying, so the cut is measured on the
  real serialized list rather than a share of the count.

`CONVS` in memory keeps everything, and a notice says what will not survive a reload:
some pictures (the oldest conversations' first), or whole conversations. It comes once a
session, and again only if it gets worse.

Deleted conversations must not come back either: an empty list clears the key, and when
nothing new fits the stored list keeps only the conversations still in `CONVS` (clearing
it would drop the older ones too).

The page has no JS test harness. The static checks read the source of index.html; the
behaviour checks run the page's own functions under node against a localStorage with a
quota, and are skipped where node is not installed.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"
KEY = "colibri.local.convs"
NOW = 1700000000000   # the page's clock under the harness: the open conversation's stamp changes nothing
FUNCTIONS = ("picCount", "noPics", "mergeConvs", "goneConvs", "saveConvs", "noteLost")
HELPERS = ("load", "save")
PICTURES = ("La memoria del browser è piena: alcune immagini, a partire dalle chat più vecchie, "
            "non ci saranno più dopo aver ricaricato la pagina. Salva ora quello che ti serve.")
CHATS = ("La memoria del browser è piena: alcune chat non ci saranno più dopo aver ricaricato la pagina. "
         "Salva ora quello che ti serve.")
NEW_STRINGS = (PICTURES, CHATS, "Immagine non più salvata in questo browser")


def function_source(source, name):
    """`function name(...){...}` up to its matching closing brace"""
    head = re.search(rf"function\s+{name}\s*\([^)]*\)\s*\{{", source)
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
# browser with storage disabled does. `runs` are the successive states of CONVS saved in
# one session; `cur` is the index of the open conversation in each. `$('#lostNote')` is a fake
# notice that records each text written to it; `close` closes it after every run but the last.
# One tab: a stored conversation a run leaves out was deleted here, so it goes in the deleted
# list as the delete button puts it (#3432), a key the quota does not count, and saveConvs's
# merge with the stored list must keep every conversation of CONVS (it may reorder them and
# stamp the open one: every test conversation carries the harness's clock as its stamp
# already, so the stamp changes no byte).
HARNESS = r"""
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
Date.now = () => NOW;
const store = new Map(Object.entries(input.stored));
const GONE = input.key + '.gone';
const used = () => [...store].filter(([k]) => k !== GONE).reduce((n, [k, v]) => n + k.length + v.length, 0);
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
let CONVS = [], cur = null;
if (input.raw !== null) store.set(input.key, input.raw);
const notes = [];
const note = { hidden: true, querySelector: () => ({ set textContent(v) { notes.push(v); } }) };
const $ = sel => { if (sel !== '#lostNote') throw new Error('unexpected ' + sel); return note; };
PAGE_CODE
let threw = null, untouched = true;
try {
  for (const [r, run] of input.runs.entries()) {
    CONVS = run; cur = input.cur === null ? null : CONVS[input.cur];
    let old = []; try { old = JSON.parse(store.get(input.key) || '[]'); } catch (e) {}
    const ids = new Set(CONVS.map(c => c.id)), gone = JSON.parse(store.get(GONE) || '{}');
    for (const c of Array.isArray(old) ? old : []) if (c && c.id && !ids.has(c.id)) gone[c.id] = Date.now();
    if (Object.keys(gone).length) store.set(GONE, JSON.stringify(gone));
    saveConvs();
    const after = new Set(CONVS.map(c => c.id));
    untouched = untouched && [...ids].every(id => after.has(id));
    if (input.close && r < input.runs.length - 1) note.hidden = true;
  }
} catch (e) { threw = String(e); }
process.stdout.write(JSON.stringify({ stored: Object.fromEntries(store), threw, notes, untouched, shown: !note.hidden }));
"""


def conv(i, size=10, pics=0, drawn=False):
    messages = [{"role": "user", "content": "x" * size}]
    if pics:
        # each picture its own content (same size), so a test can tell which ones were kept
        messages[0]["images"] = [f"data:image/jpeg;base64,{k % 10}" + "A" * 999 for k in range(pics)]
    if drawn:
        messages.append({"role": "assistant", "content": "", "image": "data:image/jpeg;base64," + "B" * 1000,
                         "imageInfo": {"width": 64, "height": 64}})
    return {"id": f"c{i}", "title": f"chat {i}", "t": 0, "u": NOW, "messages": messages}


def stripped(c, n=None):
    """the stored form of a conversation whose first n pictures (all by default) were dropped"""
    out = json.loads(json.dumps(c))
    left = float("inf") if n is None else n
    for m in out["messages"]:
        k = min(left, len(m.get("images") or []))
        left -= k
        if k:
            m["images"] = m["images"][k:]
            m["imagesLost"] = k
        if m.get("image") and left > 0:
            left -= 1
            del m["image"]
            m["imageLost"] = True
    return out


def size(convs):
    """characters the stored list takes, as JSON.stringify writes it"""
    return len(KEY) + len(json.dumps(convs, separators=(",", ":"), ensure_ascii=False))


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

    def test_saveConvs_leaves_the_list_in_memory_alone(self):
        # its one assignment merges the other tabs' changes in (#3432): every conversation of
        # CONVS stays, but one deleted in another tab; what fits the quota never trims it
        rest = re.sub(r"\bCONVS\s*=\s*mergeConvs\(CONVS,", "", self.fn, count=1)
        self.assertIsNone(re.search(r"\bCONVS\s*=[^=]", rest), "saveConvs must not replace CONVS but by the tabs' merge")
        self.assertIn("removeItem", self.fn, "saveConvs never clears the stored conversations")

    def test_the_thread_renders_a_placeholder_for_dropped_pictures(self):
        user = function_source(self.page, "msgNode")
        self.assertRegex(user, r"lostPic\(\)\.repeat\(\s*msg\.imagesLost\|\|0\)\+\(msg\.images",
                         "a user turn shows one placeholder a dropped picture, before the pictures it kept")
        self.assertRegex(function_source(self.page, "asstInner"), r"msg\.imageLost\)\s*h\s*\+=\s*lostPic\(\)",
                         "a drawn picture that was dropped shows a placeholder")

    def test_the_notice_is_announced(self):
        self.assertRegex(self.page, r'id="lostNote"[^>]*role="status"')

    def test_the_new_strings_have_their_translations(self):
        langs = re.search(r"LANGS=\{(.+?)\};", self.page).group(1)
        count = len(re.findall(r"(?:^|,)\s*'?[\w-]+'?\s*:", langs)) - 1   # every language but Italian
        for s in NEW_STRINGS:
            with self.subTest(s=s):
                self.assertIn(s, self.page)
                self.assertEqual(self.page.count(json.dumps(s, ensure_ascii=False) + ":"), count,
                                 "each language needs its I18N entry")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class SaveConvsBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = PAGE.read_text(encoding="utf-8")
        code = []
        for name in HELPERS:
            m = re.search(rf"^const\s+{name}\s*=.*$", page, re.M)
            if m is None:
                raise AssertionError(f"the {name}() helper was not found in ui/index.html")
            code.append(m.group(0))
        code += [function_source(page, name) for name in FUNCTIONS]
        cls.script = HARNESS.replace("PAGE_CODE", "\n".join(code)).replace("NOW;", f"{NOW};", 1)

    def run_page(self, convs, stored=None, quota=10**7, broken=False, raw=None, cur=None, times=1, then=(),
                 close=False):
        stored = {KEY: json.dumps(stored)} if stored is not None else {}
        payload = json.dumps({"runs": [convs] * times + list(then), "stored": stored, "quota": quota,
                              "broken": broken, "key": KEY, "raw": raw, "cur": cur, "close": close})
        out = subprocess.run(["node", "-e", self.script], input=payload, capture_output=True,
                             text=True, encoding="utf-8", timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        result = json.loads(out.stdout)
        self.assertIsNone(result["threw"], "saveConvs must not throw")
        self.assertTrue(result["untouched"], "saveConvs must keep every conversation of CONVS")
        value = result["stored"].get(KEY)
        self.last_shown = result["shown"]
        return (None if value is None else json.loads(value)), result["notes"]

    def run_save(self, convs, **kw):
        return self.run_page(convs, **kw)[0]

    # what fits is stored as it is

    def test_saves_the_list(self):
        convs = [conv(1), conv(2)]
        self.assertEqual(self.run_page(convs, stored=[conv(1)]), (convs, []))

    def test_keeps_at_most_100(self):
        convs = [conv(i, size=1) for i in range(130)]
        self.assertEqual(self.run_save(convs), convs[:100])

    # deleted conversations do not come back

    def test_deleting_the_last_conversation_clears_the_key(self):
        self.assertEqual(self.run_page([], stored=[conv(1)]), (None, []))

    def test_deleting_one_of_two_keeps_the_other(self):
        self.assertEqual(self.run_save([conv(2)], stored=[conv(1), conv(2)]), [conv(2)])

    # a new photo conversation over the quota: pictures go first, oldest first

    def test_a_photo_conversation_over_the_quota_strips_the_oldest_pictures_first(self):
        convs = [conv("new", pics=1), conv(2, pics=1), conv(1, pics=1), conv(0, pics=1)]
        # room for everything but one picture
        quota = size(convs) - 500
        stored, notes = self.run_page(convs, cur=0, quota=quota)
        self.assertEqual(stored, convs[:3] + [stripped(convs[3])])
        self.assertEqual(notes, [PICTURES])

    def test_older_conversations_survive_while_their_pictures_can_make_room(self):
        convs = [conv("new", pics=2), conv(2, pics=1, drawn=True), conv(1, pics=2), conv(0)]
        # the open conversation's pictures fit, the older ones' do not
        quota = size([convs[0]] + [stripped(c) for c in convs[1:]]) + 10
        stored, notes = self.run_page(convs, cur=0, quota=quota)
        self.assertEqual(stored, [convs[0]] + [stripped(c) for c in convs[1:]])
        self.assertEqual(notes, [PICTURES])

    def test_the_open_conversation_keeps_its_pictures_longest(self):
        # the open conversation is an old one the user went back to
        convs = [conv(3, pics=1), conv(2, pics=1), conv("open", pics=1), conv(0, pics=1)]
        quota = size([stripped(c) for c in convs]) + 1100
        stored, _ = self.run_page(convs, cur=2, quota=quota)
        self.assertEqual(stored, [stripped(convs[0]), stripped(convs[1]), convs[2], stripped(convs[3])])

    def test_only_as_many_pictures_go_as_needed(self):
        convs = [conv("new", pics=5)]
        quota = size([stripped(convs[0], 2)])
        stored, notes = self.run_page(convs, cur=0, quota=quota)
        self.assertEqual(stored, [stripped(convs[0], 2)], "the 2 oldest pictures go, the 3 newest stay")
        self.assertEqual(notes, [PICTURES])

    def test_pictures_go_one_at_a_time_across_conversations(self):
        convs = [conv("new", pics=1), conv(1, pics=2), conv(0, pics=2)]
        quota = size([convs[0], convs[1], stripped(convs[2])]) + 400
        stored, _ = self.run_page(convs, cur=0, quota=quota)
        self.assertEqual(stored, [convs[0], convs[1], stripped(convs[2])])

    def test_without_an_open_conversation_the_newest_pictures_go_last(self):
        convs = [conv(2, pics=1), conv(1, pics=1), conv(0, pics=1)]
        quota = size([convs[0], stripped(convs[1]), stripped(convs[2])])
        self.assertEqual(self.run_save(convs, quota=quota), [convs[0], stripped(convs[1]), stripped(convs[2])])

    def test_when_pictures_are_not_enough_whole_conversations_go_too(self):
        convs = [conv("new", pics=1), conv(1, size=300, pics=1), conv(0, size=300, pics=1)]
        quota = size([stripped(c) for c in convs[:2]]) + 10
        stored, notes = self.run_page(convs, cur=0, quota=quota)
        self.assertEqual(stored, [stripped(c) for c in convs[:2]])
        self.assertEqual(notes, [CHATS])

    def test_pictures_go_before_any_whole_conversation(self):
        convs = [conv("new", pics=3), conv(1), conv(0)]
        quota = size([stripped(convs[0])] + convs[1:]) + 10
        stored, notes = self.run_page(convs, cur=0, quota=quota)
        self.assertEqual(stored, [stripped(convs[0])] + convs[1:])
        self.assertEqual(notes, [PICTURES], "only pictures are lost")

    # whole conversations: oldest first, as many as the measured quota needs

    def test_whole_conversations_go_oldest_first_and_only_as_many_as_needed(self):
        convs = [conv(i, size=300) for i in range(10)]
        quota = 2500
        keep = max(n for n in range(1, 11) if size(convs[:n]) <= quota)
        self.assertGreater(keep, 4, "the old cut (30% of the count each try) kept only 4 here")
        stored, notes = self.run_page(convs, cur=0, stored=[conv(99)], quota=quota)
        self.assertEqual(stored, convs[:keep])
        self.assertEqual(notes, [CHATS])

    def test_the_open_conversation_is_never_dropped(self):
        convs = [conv(2, size=300), conv(1, size=300), conv("open", size=300)]
        quota = size([convs[0], convs[2]])
        self.assertEqual(self.run_save(convs, cur=2, quota=quota), [convs[0], convs[2]])

    # a single conversation larger than the quota

    def test_a_single_photo_conversation_larger_than_the_quota_keeps_its_text(self):
        convs = [conv("new", pics=6, drawn=True)]
        stored, notes = self.run_page(convs, cur=0, quota=size([stripped(convs[0])]) + 10)
        self.assertEqual(stored, [stripped(convs[0])])
        self.assertEqual(notes, [PICTURES])

    def test_too_large_newest_keeps_the_older_stored_conversations(self):
        older = [conv(1), conv(2)]
        stored, notes = self.run_page([conv("new", size=5000)] + older, stored=older, quota=3000, cur=0)
        self.assertEqual(stored, older)
        self.assertEqual(notes, [CHATS], "the new conversation is not stored: say so")

    def test_too_large_newest_still_drops_a_deleted_conversation(self):
        older = [conv(1), conv(2)]
        stored = older + [conv("deleted")]
        self.assertEqual(self.run_save([conv("new", size=5000)] + older, stored=stored, quota=3000), older)

    def test_too_large_only_conversation_keeps_its_stored_copy(self):
        stored, notes = self.run_page([conv(1, size=5000)], stored=[conv(1)], quota=3000, cur=0)
        self.assertEqual(stored, [conv(1)])
        self.assertEqual(notes, [CHATS], "its new messages are not stored: say so")

    def test_too_large_only_conversation_clears_a_deleted_one(self):
        self.assertIsNone(self.run_save([conv("new", size=5000)], stored=[conv("deleted")], quota=3000))

    def test_too_large_with_an_unreadable_stored_value_clears_it(self):
        for raw in ("{not json", '{"a":1}', "[1,null]"):
            with self.subTest(raw=raw):
                self.assertIsNone(self.run_save([conv("new", size=5000)], raw=raw, quota=3000))

    # the notice

    def test_the_notice_comes_once_a_session(self):
        convs = [conv("new", pics=1), conv(0, pics=1)]
        _, notes = self.run_page(convs, cur=0, quota=size(convs) - 500, times=3)
        self.assertEqual(len(notes), 1)

    def test_no_notice_when_everything_fits(self):
        _, notes = self.run_page([conv(1, pics=2)], cur=0, times=2)
        self.assertEqual(notes, [])

    def test_the_notice_comes_again_when_whole_conversations_start_to_go(self):
        pictures = [conv("new", pics=1), conv(0, pics=1)]
        quota = size(pictures) - 500
        texts = [conv("new")] + [conv(i, size=quota // 2) for i in range(3)]   # the oldest have to go
        _, notes = self.run_page(pictures, cur=0, quota=quota, then=[texts, texts, pictures])
        self.assertEqual(notes, [PICTURES, CHATS], "once a level, never back to the milder one")

    def test_a_closed_notice_opens_again_when_it_gets_worse(self):
        pictures = [conv("new", pics=1), conv(0, pics=1)]
        quota = size(pictures) - 500
        texts = [conv("new")] + [conv(i, size=quota // 2) for i in range(3)]
        _, notes = self.run_page(pictures, cur=0, quota=quota, then=[pictures], close=True)
        self.assertEqual((notes, self.last_shown), ([PICTURES], False), "nothing got worse: it stays closed")
        _, notes = self.run_page(pictures, cur=0, quota=quota, then=[texts], close=True)
        self.assertEqual((notes, self.last_shown), ([PICTURES, CHATS], True))

    def test_a_deleted_conversation_is_not_reported_as_lost(self):
        self.assertEqual(self.run_page([conv(2)], stored=[conv(1), conv(2)])[1], [])

    def test_the_model_is_told_about_dropped_pictures(self):
        page = PAGE.read_text(encoding="utf-8")
        script = "\n".join([
            "const readsImages = () => true;",
            function_source(page, "msgText"),
            function_source(page, "apiMsg"),
            "process.stdout.write(JSON.stringify(["
            "apiMsg({role:'user',content:'',images:[],imagesLost:1}),"
            "apiMsg({role:'user',content:'and these?',images:['data:x'],imagesLost:2}),"
            "apiMsg({role:'user',content:'hi',images:[]})]))",
        ])
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        one, two, plain = json.loads(out.stdout)
        self.assertEqual(one["content"], "[A picture attached here is no longer available.]\n\n")
        self.assertEqual(two["content"][0], {"type": "text",
                         "text": "[2 pictures attached here are no longer available.]\n\nand these?"})
        self.assertEqual(plain["content"], "hi")

    def test_an_edit_whose_picture_was_dropped_is_not_redrawn_from_the_prompt(self):
        page = PAGE.read_text(encoding="utf-8")
        script = "\n".join([
            "const said = []; const say = s => said.push(s); const pictureMode = () => 'edit';",
            function_source(page, "validImageTurn"),
            "process.stdout.write(JSON.stringify({said, ok: ["
            "validImageTurn({role:'user',content:'make the sky red',images:[],imagesLost:1}),"
            "validImageTurn({role:'user',content:'a red sky',images:[]}),"
            "validImageTurn({role:'user',content:'make the sky red',images:['data:x']})]}))",
        ])
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        result = json.loads(out.stdout)
        self.assertEqual(result["ok"], [False, True, True], "only the edit that lost its picture is stopped")
        self.assertEqual(result["said"], ["Allega di nuovo l’immagine per questo modello."])

    def test_storage_that_throws_does_not_break_the_page(self):
        self.assertEqual(self.run_page([], broken=True)[1], [])
        self.assertEqual(self.run_page([conv(1)], broken=True)[1], [CHATS], "nothing is kept: say so")


if __name__ == "__main__":
    unittest.main()
