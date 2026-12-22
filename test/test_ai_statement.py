"""The ``AI statement`` check (``.github/workflows/ai-statement.yml``).

Runs the workflow's own inline Python on pull request descriptions built from
``.github/PULL_REQUEST_TEMPLATE.md``. A box counts only when a reviewer can see
it: inside the "## AI assistance" section, and not inside an HTML comment or a
fenced code block. Before, a ticked box hidden in a comment passed the check
while the rendered description showed no box ticked.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ai-statement.yml"
TEMPLATE = (ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text()

HEADING = "## AI assistance\n"
NONE_BOX = "- [ ] No AI tools were used."
USED_BOX = (
    "- [ ] AI tools were used, and I (a human) have read every changed line, "
    "run the tests myself, and can explain the change in my own words."
)
TOOLS = "Tools used and for which parts:"
TICKED_NONE = NONE_BOX.replace("[ ]", "[x]")
TICKED_USED = USED_BOX.replace("[ ]", "[x]")
PASSED = "AI assistance section filled in."


def _script():
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["ai-statement"]["steps"]
    (step,) = [s for s in steps if s.get("name") == "Check the AI assistance section"]
    assert step["shell"] == "python"
    return textwrap.dedent(step["run"])


SCRIPT = _script()


def _check(body):
    env = dict(os.environ, PR_BODY=body)
    return subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, text=True, capture_output=True
    )


def _in_section(text):
    """The template with ``text`` placed right under the AI assistance heading."""
    return TEMPLATE.replace(HEADING, HEADING + text)


def test_template_has_the_expected_unticked_section():
    for line in (HEADING, NONE_BOX, USED_BOX, TOOLS):
        assert TEMPLATE.count(line) == 1, line


VISIBLE = {
    "no AI ticked": TEMPLATE.replace(NONE_BOX, TICKED_NONE),
    "no AI ticked, capital X": TEMPLATE.replace(
        NONE_BOX, NONE_BOX.replace("[ ]", "[X]")
    ),
    "no AI ticked, Windows line endings": TEMPLATE.replace(
        NONE_BOX, TICKED_NONE
    ).replace("\n", "\r\n"),
    "AI used, tools on the same line": TEMPLATE.replace(USED_BOX, TICKED_USED).replace(
        TOOLS, TOOLS + " Claude, for the tests"
    ),
    "AI used, tools on the next line": TEMPLATE.replace(USED_BOX, TICKED_USED).replace(
        TOOLS, TOOLS + "\n\nClaude, for the tests\n"
    ),
    # A hidden tick of the other box does not count either way.
    "no AI ticked, other box ticked in a comment": TEMPLATE.replace(
        NONE_BOX, TICKED_NONE
    ).replace(HEADING, HEADING + f"<!-- {TICKED_USED} -->\n"),
    # Inside a fence a comment is plain text, so it hides nothing after the fence.
    "no AI ticked after a fence that shows an unclosed comment": TEMPLATE.replace(
        NONE_BOX, TICKED_NONE
    ).replace(HEADING, HEADING + "```\n<!-- not a comment here\n```\n"),
}


@pytest.mark.parametrize("name", sorted(VISIBLE))
def test_visible_declaration_passes(name):
    result = _check(VISIBLE[name])
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == PASSED


NOT_VISIBLE = {
    "untouched template": TEMPLATE,
    "both boxes ticked": TEMPLATE.replace(NONE_BOX, TICKED_NONE).replace(
        USED_BOX, TICKED_USED
    ),
    "AI used, no tools named": TEMPLATE.replace(USED_BOX, TICKED_USED),
    "AI used, tools named only in a comment": TEMPLATE.replace(
        USED_BOX, TICKED_USED
    ).replace(TOOLS, TOOLS + " <!-- Claude -->"),
    # The cases from the report: ticks a reviewer cannot see.
    "no AI ticked inside a one-line comment": _in_section(f"<!-- {TICKED_NONE} -->\n"),
    "no AI ticked inside a multi-line comment": _in_section(
        f"<!--\n{TICKED_NONE}\n-->\n"
    ),
    "AI used ticked inside a comment": _in_section(
        f"<!--\n{TICKED_USED}\n-->\n"
    ).replace(TOOLS, TOOLS + " Claude"),
    "no AI ticked inside a backtick fence": _in_section(
        f"```text\n{TICKED_NONE}\n```\n"
    ),
    "no AI ticked inside a tilde fence": _in_section(f"~~~\n{TICKED_NONE}\n~~~\n"),
    "no AI ticked inside a four-backtick fence holding three": _in_section(
        f"````\n```\n{TICKED_NONE}\n````\n"
    ),
    "no AI ticked after an unclosed comment": _in_section(f"<!--\n{TICKED_NONE}\n"),
    "no AI ticked after an unclosed fence": _in_section(f"```\n{TICKED_NONE}\n"),
    "no AI ticked after the description": TEMPLATE + f"\n{TICKED_NONE}\n",
    "no AI ticked in another section": TEMPLATE.replace(
        "## What this changes and why\n",
        f"## What this changes and why\n\n{TICKED_NONE}\n",
    ),
    "heading removed": TEMPLATE.replace(NONE_BOX, TICKED_NONE).replace(HEADING, ""),
    "heading hidden in a comment": TEMPLATE.replace(NONE_BOX, TICKED_NONE).replace(
        HEADING, f"<!--\n{HEADING}-->\n"
    ),
    "empty description": "",
}


@pytest.mark.parametrize("name", sorted(NOT_VISIBLE))
def test_declaration_a_reviewer_cannot_see_fails(name):
    result = _check(NOT_VISIBLE[name])
    assert result.returncode != 0
    assert PASSED not in result.stdout
