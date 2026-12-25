"""The tutorial's commands must stay valid as the command line changes, the runbook must give the
preflight's real defaults, and the study guide's examples must print what it shows."""
import argparse
import pathlib
import pkgutil
import re
import shlex

import pytest

from harmonifl import cli

TUTORIAL = pathlib.Path(__file__).parents[1] / "docs/20-tutorial.md"
RUNBOOK = pathlib.Path(__file__).parents[1] / "docs/12-real-eicu-runbook.md"
GUIDE = pathlib.Path(__file__).parents[1] / "docs/22-how-it-works.md"


class Parsed(Exception):
    pass


def test_tutorial_commands_parse(monkeypatch):
    text = TUTORIAL.read_text()
    code = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.S))
    commands = [shlex.split(line, comments=True)[1:] for line in code.splitlines() if line.startswith("harmonifl ")]
    assert len(commands) >= 6
    parse = argparse.ArgumentParser.parse_args

    def stop_after_parsing(self, *args):
        raise Parsed(parse(self, *args))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parsing)
    for argv in commands:
        try:
            cli.main(argv)
        except Parsed:
            continue
        except SystemExit as stop:  # --help exits 0; an unknown command or flag exits 2
            assert stop.code == 0, argv
    for path in re.findall(r"scripts/\S+?\.(?:sh|py)", text):
        assert (TUTORIAL.parents[1] / path).exists(), path


def test_runbook_gives_the_preflights_measured_defaults(monkeypatch):
    parse = argparse.ArgumentParser.parse_args

    def stop_after_parsing(self, *args):
        raise Parsed(parse(self, *args))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parsing)
    with pytest.raises(Parsed) as parsed:
        cli.main(["preflight-eicu", "--eicu-dir", "eicu", "--out", "out"])
    a = parsed.value.args[0]
    text = RUNBOOK.read_text()
    step0 = next(line for line in text.splitlines() if line.startswith("0. `harmonifl preflight-eicu"))
    assert f"has {a.min_free_gib:g} GiB free" in step0 and f"has {a.min_memory_gib:g} GiB of memory" in step0
    assert "placeholder" not in step0 and "#what-the-preflight-asks-for" in step0
    asks = text.split("### What the preflight asks for", 1)[1].split("\n## ", 1)[0]
    assert f"{a.min_free_gib:g} GiB of free disk and {a.min_memory_gib:g} GiB of memory" in asks


def test_study_guide_examples_print_what_it_shows(capsys):
    text = GUIDE.read_text()
    examples = re.findall(r"```python\n(.*?)```\n\nOutput:\n\n```text\n(.*?)```", text, re.S)
    assert examples and len(examples) == text.count("```python")
    for code, shown in examples:
        exec(compile(code, str(GUIDE), "exec"), {})
        assert capsys.readouterr().out == shown


def test_study_guide_names_only_code_that_exists():
    text = GUIDE.read_text()
    names = set(re.findall(r"`(harmonifl(?:\.\w+)+)`", text))
    assert len(names) >= 10
    for name in names:
        pkgutil.resolve_name(name)  # ImportError or AttributeError names a function that moved
    for path in re.findall(r"`((?:harmonifl|tests|scripts)/[\w/.-]+)`", text):
        assert (GUIDE.parents[1] / path).exists(), path
    tests = "".join(p.read_text() for p in (GUIDE.parents[1] / "tests").glob("test_*.py"))
    for test in re.findall(r"`(test_\w+)`", text):
        assert f"def {test}(" in tests, test
