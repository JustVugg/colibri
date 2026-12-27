"""The settings reference covers the public top-level CLI commands.

The source checkout builds the parser from c/coli and the full terminal
modules. Scan both so those commands stay discoverable in the reference.
"""
import re
import unittest
from pathlib import Path

C_DIR = Path(__file__).resolve().parent.parent
PARSER_SOURCES = ("coli", "launch.py", "connect.py", "commands.py")
SETTINGS = C_DIR.parent / "docs" / "SETTINGS.md"


def coli_subcommands():
    # The cluster worker and coordinator use a separate nested parser.
    commands = set()
    for source in PARSER_SOURCES:
        text = (C_DIR / source).read_text(encoding="utf-8")
        commands.update(re.findall(r'\bsub\.add_parser\(\s*"([a-z][a-z0-9_-]*)"', text))
    # The installer uses verify-index internally and its help is suppressed.
    return commands - {"verify-index"}


def documented_subcommands():
    text = SETTINGS.read_text(encoding="utf-8")
    table = text.split("### Subcommands", 1)[1].split("\n### ", 1)[0]
    # A row starts with the command's name, maybe followed by its arguments:
    # | `run "<prompt>"` |, | `cluster coordinator` / `cluster worker` |.
    return set(re.findall(r"^\| `([a-z][a-z0-9_-]*)", table, re.M))


class SettingsDocSubcommandsTest(unittest.TestCase):
    def test_parser_scan_finds_the_subcommands(self):
        # Guards the regex itself: a scan that found nothing would pass below.
        self.assertTrue({"serve", "setup", "cluster", "launch", "connect", "models"}
                        <= coli_subcommands())

    def test_every_subcommand_is_in_the_table(self):
        missing = sorted(coli_subcommands() - documented_subcommands())
        self.assertEqual(missing, [], "CLI subcommands missing from docs/SETTINGS.md's "
                                      "Subcommands table: " + ", ".join(missing))

    def test_table_names_no_removed_subcommand(self):
        stale = sorted(documented_subcommands() - coli_subcommands())
        self.assertEqual(stale, [], "docs/SETTINGS.md lists commands the CLI does not expose: "
                                    + ", ".join(stale))


if __name__ == "__main__":
    unittest.main()
