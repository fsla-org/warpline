"""A CARD READ FOR A PERSON (`warpline card`, `warpline/card.py`, docs/guides/commands.md#the-common-card) over the shipped card: every
key of the file printed once in each format, the sections and the keys asked for, a key the card does not hold refused with the
nearest keys, the markdown's tables well formed and its bytes the same every time, and each shipped card's committed page
(`docs/cards/<slug>.md`) what the verb writes, its freshness check (fsla-devtools' `committed_file`) refusing a page whose card
changed a value. No GPU."""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from warpline import card as card_mod, cli, command, facts

SHIPPED = "h100-80gb-hbm3"
#: the committed pages and fsla-devtools' freshness check, the Bazel test's runfiles
PAGES = [Path(p) for p in os.environ.get("CARD_PAGES", "").split()]
CHECK = os.environ.get("COMMITTED_FILE_CHECK", "")


def run(*argv, card: str | None = SHIPPED) -> tuple[int, str, str]:
    """`warpline card` with `argv`, the H100's card named where `argv` names none (`card=None`: no card named)."""
    out, err = io.StringIO(), io.StringIO()
    named = [] if card is None or "--card" in argv else ["--card", card]
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = command.main(["card", *named, *argv], modules=[cli])
    return code, out.getvalue(), err.getvalue()


def file_keys(path: Path) -> list[str]:
    """Every key of a card's file, read from its JSON alone: a fact's name, a row's label, a cost's and a measure's, a row or a
    measure on fewer SMs than the table's ` on <N> SMs`."""
    doc = json.loads(path.read_text())
    rates = doc["rates"]
    keys = list(doc["facts"])
    seen = set()
    for r in rates["rows"]:
        stream = r["stream"]
        label = (f"l2.shared@{r['footprint']}" if stream == "l2.shared" else
                 f"tensor {r['shape']} {r['dtype']}" if stream == "tensor" else stream)
        label += "" if r.get("sms", rates["sms"]) == rates["sms"] else f" on {r['sms']} SMs"
        if label not in seen:              # a probe's table writes a row a situation: one key
            seen.add(label)
            keys.append(label)
    schema = json.loads((facts.HERE / "schema.json").read_text())["rates"]
    costs = {c["name"]: c["keyed_by"] for c in schema["costs"]}
    measures = {m["name"]: list(m["keyed_by"]) for m in schema["measures"]}
    keys += [" ".join([c["cost"], *(c[k] for k in costs[c["cost"]])]) for c in rates["costs"]]
    for m in rates["measures"]:
        on = "" if m.get("sms", rates["sms"]) == rates["sms"] else f" on {m['sms']} SMs"
        keys.append(" ".join([m["measure"], *(str(m[k]) for k in measures[m["measure"]])]) + on)
    return keys


def text_keys(out: str) -> list[str]:
    """The keys a text print names: each entry's first line, two spaces in, its key then ` (` (a row) or ` = ` (the rest)."""
    found = []
    for line in out.splitlines():
        m = re.match(r"^  (\S.*?)(?: \(\d+ SMs\)$| = )", line)
        if m and not line.startswith(("  source:", "  about:", "  meaning:", "  situation ")):
            found.append(m.group(1))
    return found


def markdown_keys(out: str) -> list[str]:
    """The keys a markdown print names: each table line whose first cell is a key in code font."""
    return re.findall(r"^\| `([^`]+)` \|", out, re.M)


def tables(out: str) -> list[list[str]]:
    """The markdown's tables, each its lines."""
    found, current = [], []
    for line in out.splitlines() + [""]:
        if line.startswith("|"):
            current.append(line)
        elif current:
            found.append(current)
            current = []
    return found


def cells(line: str) -> int:
    return len(re.split(r"(?<!\\)\|", line)) - 2


class EveryKey(unittest.TestCase):
    def test_every_key_of_the_file_is_printed_once_in_each_format(self):
        keys = file_keys(facts.rated_cards()[SHIPPED])
        self.assertEqual(len(keys), len(set(keys)))
        for form, read in (("text", text_keys), ("markdown", markdown_keys)):
            code, out, err = run("--card", SHIPPED, "--format", form)
            self.assertEqual((code, err), (0, ""))
            printed = read(out)
            self.assertEqual(sorted(printed), sorted(keys), form)
            self.assertEqual(len(printed), len(set(printed)), form)

    def test_with_several_cards_shipped_the_verb_asks_which(self):
        self.assertEqual(sorted(facts.rated_cards()), ["b200", SHIPPED])
        code, out, err = run(card=None)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("name the card (--card): warpline ships rates for b200, h100-80gb-hbm3", err)
        self.assertEqual(run("--card", SHIPPED)[1], run("--card", "NVIDIA H100 80GB HBM3")[1])

    def test_a_value_is_the_files_and_nothing_is_derived(self):
        code, out, _ = run("issue.float", "shared.port cp.async.cg", "issue.placed LDS 1 1 1")
        self.assertEqual(code, 0)
        self.assertIn("  shared.port cp.async.cg = 0.28901 cycles a 128 bytes (op cp.async.cg)", out)
        self.assertIn("    at 1.1997 GHz: 3.95532", out)
        rate = facts.rates_of(SHIPPED).measure("issue.placed", "LDS", 1, 1, 1).rate
        self.assertIn(f"  issue.placed LDS 1 1 1 = {rate!r} warp instructions a cycle an SM", out)
        self.assertNotIn(repr(1 / rate), out)                               # its dependent latency is the reader's

    def test_a_stream_the_schema_gives_no_meaning_says_so(self):
        _, out, _ = run("hbm.read")
        self.assertIn("stream hbm.read: bytes a nanosecond\n  meaning: none stated\n", out)


class Filters(unittest.TestCase):
    def test_a_section_prints_the_facts_and_its_entries_alone(self):
        everything = set(file_keys(facts.rated_cards()[SHIPPED]))
        printed = {s: set(text_keys(run("--section", s)[1])) for s in card_mod.SECTIONS}
        self.assertEqual(set().union(*printed.values()), everything)
        for s, keys in printed.items():
            self.assertLessEqual({"sm_count", "l2_bytes"}, keys)
        self.assertIn("tensor m64n64k16 bf16.f32", printed["rows"])
        self.assertNotIn("handoff mbarrier.arrive 1 1", printed["rows"])
        self.assertEqual({k for k in printed["costs"] if " " in k}, {k for k in everything if k.startswith(("shared.port ", "global.reduce "))})
        self.assertIn("\nmeasures\n", run("--section", "measures")[1])
        self.assertNotIn("\nrows\n", run("--section", "measures")[1])

    def test_keys_print_their_entries_alone(self):
        asked = ["issue.float", "l2.atomic atom.global.add.u32 1 1 on 4 SMs", "sm_count"]
        for form, read in (("text", text_keys), ("markdown", markdown_keys)):
            code, out, _ = run("--format", form, *asked)
            self.assertEqual(code, 0)
            self.assertEqual(sorted(read(out)), sorted(asked), form)

    def test_an_unknown_key_is_refused_naming_the_nearest(self):
        code, out, err = run("issue.flaot")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("holds no key 'issue.flaot'; the nearest: issue.float", err)
        code, _, err = run("issue.float", "tensor m64n64k16 bf16")
        self.assertEqual(code, 2)
        self.assertIn("the nearest: tensor m64n64k16 bf16.f32", err)

    def test_a_card_that_is_no_card_is_refused(self):
        self.assertEqual(run("--card", "no-such-card")[0], 2)
        self.assertEqual(run("--card", "sm_90")[0], 2)


class Markdown(unittest.TestCase):
    def test_its_tables_are_well_formed(self):
        _, out, _ = run("--format", "markdown")
        self.assertTrue(out.endswith("\n") and not out.endswith("\n\n"))
        self.assertFalse([line for line in out.splitlines() if line != line.rstrip()])
        lines = out.splitlines()
        for table in tables(out):
            self.assertRegex(table[1], r"^\|(---\|)+$")
            self.assertEqual({cells(line) for line in table}, {cells(table[0])}, table[0])
            at = lines.index(table[0])
            self.assertEqual(lines[at - 1], "", table[0])                # a table starts after a blank line
        self.assertEqual(re.findall(r"^#{1,3} ", out, re.M)[0], "# ")

    def test_the_same_file_prints_the_same_bytes_sorted_and_untimed(self):
        first, second = run("--format", "markdown")[1], run("--format", "markdown")[1]
        self.assertEqual(first, second)
        self.assertNotRegex(first.replace(json.loads(facts.rated_cards()[SHIPPED].read_text())["rates"]["about"], ""),
                            r"\b20\d\d-?\d\d-?\d\d")                        # no date but the file's own
        keys = markdown_keys(first)
        groups = [k.split(" ")[0].split("@")[0] for k in keys if k not in ("sm_count", "l2_bytes")]
        for group in dict.fromkeys(groups):
            mine = [k for k in keys if k.split(" ")[0].split("@")[0] == group]
            self.assertEqual(mine, sorted(mine, key=card_mod._natural), group)


@unittest.skipUnless(CHECK, "the committed pages and their check are the Bazel test's runfiles")
class Pages(unittest.TestCase):
    def test_every_shipped_card_has_its_page_and_it_is_what_the_verb_writes(self):
        pages = {p.stem: p for p in PAGES}
        self.assertEqual(set(pages), set(facts.rated_cards()))
        for slug, page in pages.items():
            self.assertEqual(page.read_text(), card_mod.render(str(facts.rated_cards()[slug]), "markdown"), slug)

    def test_the_pages_freshness_check_refuses_a_changed_card_value(self):
        page = next(p for p in PAGES if p.stem == SHIPPED)
        doc = json.loads(facts.rated_cards()[SHIPPED].read_text())
        with tempfile.TemporaryDirectory() as tmp:
            for name, change in (("same", None), ("changed", 3.96)):
                if change is not None:
                    row = next(r for r in doc["rates"]["rows"] if r["stream"] == "issue.float")
                    row["points"][0]["rate"] = change
                card = Path(tmp, f"{name}.json")
                card.write_text(json.dumps(doc))
                written = Path(tmp, f"{name}.md")
                written.write_text(card_mod.render(str(card), "markdown"))
                got = subprocess.run([sys.executable, CHECK, "--committed", str(page), "--graph", str(written),
                                      "--update", f"//docs/cards:{SHIPPED}_update"], capture_output=True, text=True)
                self.assertEqual(got.returncode, 0 if change is None else 1, got.stdout)
                if change is not None:
                    self.assertIn(f"`bazel run //docs/cards:{SHIPPED}_update` writes it", got.stdout)
                    self.assertRegex(got.stdout, r"\n\+\|.* 3\.96 \|")


if __name__ == "__main__":
    unittest.main()
