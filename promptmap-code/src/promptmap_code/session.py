"""
pm-code's model of a project: plain ``.prompt`` files whose outputs call pm tools.

A pm-code prompt
----------------
A normal promptmap prompt (no ``model_type``) with ``warm_start=true``::

    {{ config(warm_start=true, promptfiles=["pm_code"]) }}
    Build a todo CLI.

    Where you are in the pipeline:
    {{ org_outline(up=0, used_by=False) }}

    {% if previous %}
    <previous_input>...the last run's input...</previous_input>
    Your last version (revise it, don't restart):
    <previous_output>...the last run's output...</previous_output>
    {% endif %}

- **Instructions** come from the project's ``PM_CODE.md``, attached as the
  ``pm_code`` promptfile (its text goes into the prompt).  pm-code writes
  :data:`DEFAULT_INSTRUCTIONS` there when missing and keeps a block of
  promptmap's SKILL.md at its end.
- **The text** is the user's intent, in their words.  Edit the file to refine it.
- **previous**: once the prompt has run, the next run sees its last input and
  output, so an edit revises the answer instead of starting over.
  :func:`cache_check` reuses the last answer when nothing above the previous
  block changed, so reading ``previous`` does not make every run a cache miss.

A node's instructions are sections
---------------------------------
Text a prompt passes down sits in a section named after it, at the top of the
child's file::

    [plan]
    Create todo.py with add, list and done commands.
    [/plan]

    My own line: keep it under 200 lines.

Everything outside a section is the person's.

pm tools
--------
The headings in a prompt's output call pm tools (:data:`OUTPUT_TOOLS`).  A node
that already exists is never rewritten as a whole: when its creator's task for
it changes, only the creator's ``[<prompt>]`` section is replaced, so edits
outside it are kept.  The node then reruns through the cache like any changed
input (a prompt sees its previous input and output; a coding agent warm-starts
from its last change set)::

    ### coding_agent: build_cli
    Create todo.py with add, list and done commands.

    ### prompt: storage
    Work out how tasks are stored.

    ### connect: storage -> build_cli

A node the prompt's output no longer lists is dropped: its file, and everything
in its folder, moves to ``.promptmap/dropped/`` (so the person's edits can be
restored), and nodes that read it stop reading it.  An output with no create
calls drops nothing, so a failed or empty answer cannot wipe the tree.

As-built notes go up
--------------------
Every coding agent writes ``as-built.md`` (what it really built) at the root of
its code folder.  At the end of each round pm-code copies those notes into the prompt
above (a build is one round by default, so the next run picks them up) as ``[child:<agent>] ... [/child:<agent>]`` sections, so the plan is
revised against what exists.  A prompt passes on the notes it holds, so the
top prompt sees every agent's.

Agent folders
-------------
``### coding_agent: api (api)`` gives the agent its own folder in the code
folder (``project="src/api"``); without one it writes the whole code folder.
Agents in different folders run at the same time.  Agents of one output that
share a folder are chained in heading order (``inherit_coding_folder``), so
they always run one after another, in a known order, each continuing the last
one's code.

Files are tagged by what they do: ``<name>.chat.prompt`` for prompts whose
output calls pm tools, ``<name>.coding.prompt`` for coding agents (the workers
at the bottom).  The tag is not part of the node name: ``ref('plan')`` reads
``plan.chat.prompt``.

New nodes go in the prompt's own folder (``<prompt's folder>/<prompt>/``) with
``{{ ref('<prompt>') }}``, so each reads the whole output.  At most
:data:`MAX_CODING_AGENTS` coding agents and :data:`MAX_PROMPTS` prompts.
Everything else is edited in the files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from promptmap.workspace import Workspace, WorkspaceError, split_config

MAX_CODING_AGENTS = 5
MAX_PROMPTS = 5

#: The tools a prompt's output can call, as ``### <tool>: <argument>`` headings.
OUTPUT_TOOLS = {
    "coding_agent": "create a coding agent: '### coding_agent: <name>', the task under it",
    "prompt": "create a prompt: '### prompt: <name>', what it should work out under it",
    "connect": "feed one node's output into another; between two coding agents the downstream one continues "
               "the upstream's code: '### connect: <upstream> -> <downstream>'",
}

#: The map line added to every node pm-code writes.
OUTLINE = "Where you are in the pipeline:\n{{ org_outline(up=0, used_by=False) }}"

#: Splits a rendered prompt into its fresh input and the previous run's block.
PREVIOUS_MARK = "<previous_input>"

#: Every pm-code prompt ends with this: its last input and output, once it has run.
#: The last input is cut at its own previous block, so inputs never nest.
PREVIOUS_BLOCK = (
    "{% if previous %}\n"
    f"{PREVIOUS_MARK}\n"
    f"{{{{ previous.prompt.split('{PREVIOUS_MARK}')[0] | trim }}}}\n"
    "</previous_input>\n"
    "Your last version (revise it, don't restart):\n"
    "<previous_output>\n"
    "{{ previous.output }}\n"
    "</previous_output>\n"
    "{% endif %}"
)

#: The project file every pm-code prompt gets as its instructions.
INSTRUCTIONS_FILE = "PM_CODE.md"
#: The promptfile name it is attached under.
INSTRUCTIONS_PROMPTFILE = "pm_code"
#: File tags (``<name>.<tag>.prompt``): prompts whose outputs call pm tools, and coding agents.
CHAT_TAG = "chat"
CODING_TAG = "coding"

#: The config of every pm-code prompt.
PROMPT_CONFIG = {"warm_start": True, "promptfiles": [INSTRUCTIONS_PROMPTFILE]}

#: What PM_CODE.md starts as: what a prompt is, and the pm tools.
DEFAULT_INSTRUCTIONS = """\
# pm-code instructions

You are one prompt in pm-code, a tool that builds software as a promptmap pipeline of
prompts and coding agents. This file is attached to every prompt; the user can edit it.

## Your input
- Your task. A `[<node>] ... [/<node>]` section is the task from the prompt that created
  you; text outside sections is the person's and wins where the two conflict.
- `[child:<agent>] ... [/child:<agent>]` sections: as-built notes from the coding agents
  below you, saying what they really built. Revise your plan against them: fix tasks that
  missed, and do not ask again for what is already built.
- Then a map of where you sit in the pipeline and
  the outputs of the nodes you read.
- Once you have run, your **last input and output**. The user edits the intent to refine it:
  revise your last output to fit the new input instead of starting over. Where the two
  conflict, the new input wins.
- Always answer with the complete, updated answer, never just the changes.

## You can
- Plan and decide: there is no conversation, so make reasonable choices and state them.
  List open questions under a "Questions" heading; the user answers them by editing the input.
- Call pm tools, by ending your answer with the headings below.

## You cannot
- Write, run or test code. Only coding agents change code.
- See the project's files. You see what coding agents built only through their as-built
  notes.
- Browse the web or call APIs.

## pm tools

### coding_agent: <name> (<folder>)
<one self-contained coding task: what to build or change, file paths from its folder>

### prompt: <name>
<a part that needs its own thinking: what that prompt should work out>

### connect: <upstream node> -> <downstream node>

- Give 1 to 5 coding_agent headings, prompt headings only where a part is still open, and
  connect only when needed. Names use letters, digits, '_' and '-'.
- Every node you create receives your whole answer, so do not repeat shared context in
  each task.
- `(<folder>)` is optional: the folder, inside the code folder, the agent writes into, e.g.
  `(core-app)`, `(api)`, `(docs)`. Without one it writes the whole code folder.
- Split an app into folders when its parts can be built apart: agents in different folders
  run at the same time. Agents in the same folder run one after another, in the order of
  their headings, each continuing the last one's code. Keep that order when you revise.
- Give each prompt you create its own folder in its task, so its agents do not share one
  with another prompt's.
- A coding agent works on a scratch copy and its files are written into its folder when it
  finishes. One connected to another coding agent continues that agent's code.
- A coding agent continues at most one other, so chain dependent steps (a -> b -> c).
- You cannot connect into yourself.
- Leaving out a node you created before drops it, with everything it created.
"""

#: pm-code 0.3.0's "Your input" bullet (chat turns), swapped for the sections one in PM_CODE.md.
_OLD_INPUT_BULLET = """- A **chat**, newest turn at the bottom: `[user]` turns are the person's, `[user:<node>]`
  turns come from the prompt that created you, `[agent]` turns are your earlier answers.
  Answer the last user turn; keep earlier decisions unless a later turn changes them.
"""
_NEW_INPUT_BULLET = """- Your task. A `[<node>] ... [/<node>]` section is the task from the prompt that created
  you; text outside sections is the person's and wins where the two conflict.
"""

#: pm-code 0.3.3's pm tools text, before agent folders: (old, new) pairs swapped in PM_CODE.md.
_OLD_TOOL_TEXT = [
    ("""### coding_agent: <name>
<one self-contained coding task: what to build or change, file paths from the code folder>
""", """### coding_agent: <name> (<folder>)
<one self-contained coding task: what to build or change, file paths from its folder>
"""),
    ("""- A coding agent works on a scratch copy and its files are written into the code folder
  when it finishes. One connected to another coding agent continues that agent's code; one
  connected to none starts from an empty folder. Unconnected coding agents run at the same
  time: give them separate folders.
""", """- `(<folder>)` is optional: the folder, inside the code folder, the agent writes into, e.g.
  `(core-app)`, `(api)`, `(docs)`. Without one it writes the whole code folder.
- Split an app into folders when its parts can be built apart: agents in different folders
  run at the same time. Agents in the same folder run one after another, in the order of
  their headings, each continuing the last one's code. Keep that order when you revise.
- Give each prompt you create its own folder in its task, so its agents do not share one
  with another prompt's.
- A coding agent works on a scratch copy and its files are written into its folder when it
  finishes. One connected to another coding agent continues that agent's code.
"""),
]
_DROP_RULE = "- Leaving out a node you created before drops it, with everything it created.\n"

#: pm-code 0.3.2's input bullets, before as-built notes.
_AS_BUILT_BULLET = """- `[child:<agent>] ... [/child:<agent>]` sections: as-built notes from the coding agents
  below you, saying what they really built. Revise your plan against them: fix tasks that
  missed, and do not ask again for what is already built.
"""
_OLD_CANNOT_SEE = """- See the project's files or coding agents' results, unless a node that holds them is
  connected to you.
"""
_NEW_CANNOT_SEE = """- See the project's files. You see what coding agents built only through their as-built
  notes.
"""

#: The PM_CODE.md pm-code 0.2.x wrote for chats; replaced by DEFAULT_INSTRUCTIONS if unedited.
_OLD_INSTRUCTIONS_START = "# pm-code chat instructions\n"

# -- the promptmap skill, kept at the end of PM_CODE.md ------------------------------

#: The promptmap skill shipped with pm-code (a link to the repo's skills/promptmap/SKILL.md).
SKILL_FILE = "promptmap_skill.md"
_SKILL_BEGIN = ("<!-- BEGIN promptmap skill: pm-code rewrites this block on every run "
                "from promptmap's SKILL.md; edit outside it -->")
_SKILL_END = "<!-- END promptmap skill -->"
_SKILL_BLOCK = re.compile(re.escape(_SKILL_BEGIN) + r".*?" + re.escape(_SKILL_END) + r"\n?", re.DOTALL)
_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)


def skill_text() -> str | None:
    """promptmap's SKILL.md without its frontmatter, or None when pm-code was installed without it."""
    path = Path(__file__).with_name(SKILL_FILE)
    if not path.is_file():
        return None
    return _FRONTMATTER.sub("", path.read_text(encoding="utf-8")).strip()


def skill_block() -> str:
    """The marked block of :func:`skill_text` that PM_CODE.md ends with; "" without a skill."""
    text = skill_text()
    if not text:
        return ""
    return (f"{_SKILL_BEGIN}\n# Background: the promptmap skill\n\n"
            "How promptmap works, for designing the pipeline. You cannot run the commands it "
            "mentions: act through pm tools.\n\n"
            f"{text}\n{_SKILL_END}\n")


def with_skill(instructions: str) -> str:
    """*instructions* with the promptmap skill block replaced by (or ending in) the current one."""
    base = _SKILL_BLOCK.sub("", instructions).rstrip()
    block = skill_block()
    return f"{base}\n\n{block}" if block else base + "\n"


def ensure_instructions(root) -> bool:
    """Write :data:`DEFAULT_INSTRUCTIONS` to ``<root>/PM_CODE.md`` if missing; True when written.

    An unedited chat-era PM_CODE.md counts as missing.  Either way the skill
    block is brought up to date, and ``promptfiles.yml`` attaches the file as
    ``pm_code`` so ``promptmap run`` gives prompts the same instructions.
    """
    root = Path(root)
    path = root / INSTRUCTIONS_FILE
    _ensure_promptfile(root)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current.startswith(_OLD_INSTRUCTIONS_START):
            path.write_text(with_skill(DEFAULT_INSTRUCTIONS), encoding="utf-8")
            return True
        updated = current.replace(_OLD_INPUT_BULLET, _NEW_INPUT_BULLET)
        if _AS_BUILT_BULLET not in updated:
            updated = updated.replace(_NEW_INPUT_BULLET, _NEW_INPUT_BULLET + _AS_BUILT_BULLET)
        updated = updated.replace(_OLD_CANNOT_SEE, _NEW_CANNOT_SEE)
        for old, new in _OLD_TOOL_TEXT:
            updated = updated.replace(old, new)
        connect_rule = "- You cannot connect into yourself.\n"
        if _DROP_RULE not in updated and connect_rule in updated:
            updated = updated.replace(connect_rule, connect_rule + _DROP_RULE, 1)
        updated = with_skill(updated)
        if updated != current:
            path.write_text(updated, encoding="utf-8")
        return False
    path.write_text(with_skill(DEFAULT_INSTRUCTIONS), encoding="utf-8")
    return True


def _ensure_promptfile(root: Path) -> None:
    """Add ``pm_code: PM_CODE.md`` to promptfiles.yml, keeping what is there."""
    from promptmap.project_values import PROMPTFILES_FILE, load_values

    path = root / PROMPTFILES_FILE
    if path.exists() and INSTRUCTIONS_PROMPTFILE in load_values(path):
        return
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    sep = "" if not text or text.endswith("\n") else "\n"
    path.write_text(f"{text}{sep}{INSTRUCTIONS_PROMPTFILE}: {INSTRUCTIONS_FILE}\n", encoding="utf-8")


# -- caching: reading previous should not make every run a miss ------------------------------

def fresh_input(prompt: str) -> str:
    """The part of a rendered prompt above its previous block."""
    return str(prompt).split(PREVIOUS_MARK, 1)[0].strip()


def cache_check(prompt: str, previous) -> bool:
    """Reuse the last answer when the input above the previous block is unchanged.

    Only pm-code prompts carry the mark; for any other prompt this says no,
    so promptmap calls the model as usual.
    """
    last = str(getattr(previous, "prompt", "") or "")
    if PREVIOUS_MARK not in prompt:
        return False
    return fresh_input(prompt) == fresh_input(last)


# -- parsing pm tool calls ------------------------------------------------------------------

#: ``chat`` is read as ``prompt``: outputs from pm-code 0.2.x name chats.
_HEADING = re.compile(r"^#{2,4}[ \t]*(coding_agent|prompt|chat|connect)[ \t]*:[ \t]*(.+?)[ \t]*$",
                      re.IGNORECASE | re.MULTILINE)
_NAME = re.compile(r"^`?([A-Za-z0-9_-]+)`?(?:\s*\(\s*`?([^()`]*?)`?\s*\))?$")
_ARROW = re.compile(r"^`?([A-Za-z0-9_-]+)`?\s*->\s*`?([A-Za-z0-9_-]+)`?$")


@dataclass
class Call:
    """One pm tool call from a prompt's output."""

    tool: str  # a key of OUTPUT_TOOLS
    name: str  # the node created / connected from
    text: str = ""  # coding_agent task or prompt request
    target: str = ""  # connect: the downstream node
    folder: str = ""  # coding_agent: the folder in the code folder it writes into ("" = all of it)

    @property
    def label(self) -> str:
        return f"{self.tool} {self.name}" + (f" -> {self.target}" if self.target else "")


def _clean_folder(folder: str) -> str:
    """*folder* as a plain relative path ("" for none); "" too when it leaves the project."""
    parts = [p for p in PurePosixPath(folder.strip().replace("\\", "/")).parts if p not in (".", "")]
    if not parts or folder.strip().startswith("/") or ".." in parts:
        return ""
    return "/".join(parts)


@dataclass
class Plan:
    calls: list[Call]
    #: Headings left out, with why: over the limit, a name used twice, malformed.
    dropped: list[str]


def parse_plan(output: str) -> Plan:
    """The pm tool calls (``### tool: argument`` headings) in *output*."""
    output = output or ""
    matches = list(_HEADING.finditer(output))
    calls: list[Call] = []
    dropped: list[str] = []
    created: set[str] = set()
    counts = {"coding_agent": 0, "prompt": 0}
    limits = {"coding_agent": MAX_CODING_AGENTS, "prompt": MAX_PROMPTS}
    for i, m in enumerate(matches):
        tool, arg = m.group(1).lower(), m.group(2)
        tool = "prompt" if tool == "chat" else tool
        end = matches[i + 1].start() if i + 1 < len(matches) else len(output)
        text = output[m.end():end].strip()
        if tool in counts:
            name = _NAME.match(arg)
            if not name:
                dropped.append(f"{tool} {arg}: not a node name")
            elif name.group(1) in created:
                dropped.append(f"{tool} {name.group(1)}: name used twice")
            elif counts[tool] >= limits[tool]:
                dropped.append(f"{tool} {name.group(1)}: more than {limits[tool]}")
            elif not text:
                dropped.append(f"{tool} {name.group(1)}: no text under the heading")
            elif name.group(2) is not None and (tool != "coding_agent" or not _clean_folder(name.group(2))):
                dropped.append(f"{tool} {arg}: a folder must be a relative path, on a coding_agent")
            else:
                created.add(name.group(1))
                counts[tool] += 1
                calls.append(Call(tool, name.group(1), text, folder=_clean_folder(name.group(2) or "")))
        else:
            pair = _ARROW.match(arg)
            if pair:
                calls.append(Call(tool, pair.group(1), target=pair.group(2)))
            else:
                dropped.append(f"{tool} {arg}: expected '<node> -> <node>'")
    return Plan(calls, dropped)


# -- a node's instructions as sections ---------------------------------------------------------

_JINJA = re.compile(r"\{[{%#]")
#: Chat turns pm-code 0.3.0 wrote (``[user:<node>]``, ``[agent]``); dropped when a section replaces them.
_LEGACY_TURN = re.compile(r"^\[(user(?::[A-Za-z0-9_-]+)?|agent)\][ \t]?", re.MULTILINE)


def _literal(text: str) -> str:
    """*text*, kept literal with ``{% raw %}`` when it holds Jinja syntax."""
    text = text.strip()
    return "{% raw %}" + text + "{% endraw %}" if _JINJA.search(text) else text


def section(owner: str, text: str) -> str:
    """``[owner]`` / text / ``[/owner]``: the instructions *owner* passes down."""
    return f"[{owner}]\n{_literal(text)}\n[/{owner}]"


def _section_re(owner: str) -> re.Pattern:
    o = re.escape(owner)
    return re.compile(rf"^\[{o}\][ \t]*\n(.*?)^\[/{o}\][ \t]*$", re.MULTILINE | re.DOTALL)


def section_text(body: str, owner: str) -> str | None:
    """The text of *owner*'s section in *body*, or None when it has none."""
    m = _section_re(owner).search(body)
    if not m:
        return None
    text = m.group(1).strip()
    if text.startswith("{% raw %}") and text.endswith("{% endraw %}"):
        text = text[len("{% raw %}"):-len("{% endraw %}")].strip()
    return text


def set_section(body: str, owner: str, text: str) -> str:
    """*body* with *owner*'s section replaced by *text*, or added at the top.

    Only the section changes.  A file from pm-code 0.3.0 has chat turns instead:
    *owner*'s ``[user:owner]`` turns and the ``[agent]`` turns are dropped, the
    person's text is kept below the new section.
    """
    new = section(owner, text)
    m = _section_re(owner).search(body)
    if m:
        return body[:m.start()] + new + body[m.end():]
    chat, rest = split_chat(body)
    chat = _drop_legacy_turns(chat, owner)
    top = f"{new}\n\n{chat}" if chat else new
    return f"{top}\n\n{rest}".rstrip() + "\n" if rest else top + "\n"


def _drop_legacy_turns(chat: str, owner: str) -> str:
    marks = list(_LEGACY_TURN.finditer(chat))
    if not marks:
        return chat
    kept = [chat[:marks[0].start()].strip()]
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(chat)
        if m.group(1) not in ("agent", f"user:{owner}"):
            kept.append(chat[m.end():end].strip())
    return "\n\n".join(t for t in kept if t)


def split_chat(body: str) -> tuple[str, str]:
    """(the text at the top of a node's file, the rest from the map line on)."""
    for mark in (OUTLINE, PREVIOUS_BLOCK):
        if mark in body:
            chat, _, rest = body.partition(mark)
            return chat.strip(), mark + rest
    return body.strip(), ""


# -- node bodies ------------------------------------------------------------------------------

def prompt_body(intent: str, parent: str | None = None) -> str:
    """A pm-code prompt's text: the task, the map, the parent's output, then the previous block."""
    parts = [section(parent, intent) if parent else _literal(intent), OUTLINE]
    if parent:
        parts.append(_ref_block(parent))
    parts.append(PREVIOUS_BLOCK)
    return "\n\n".join(parts)


#: The file every coding agent leaves at the root of its code folder, passed up to its prompt.
AS_BUILT_FILE = "as-built.md"

#: Added to every coding agent pm-code writes.
AS_BUILT_TASK = (f"When you finish, write {AS_BUILT_FILE} at the root of the code folder: what you built and "
                 "where, how to run and test it, where you differ from the task and why, and what is still "
                 "missing. Keep it short; the prompt that planned you reads it.")


def coding_agent_body(task: str, parent: str) -> str:
    return "\n\n".join([section(parent, task), OUTLINE, AS_BUILT_TASK, _ref_block(parent)])


def add_above_outline(body: str, text: str) -> str:
    """*body* with *text* added at the end of the text above the map line."""
    top, rest = split_chat(body)
    top = f"{top}\n\n{text.strip()}" if top else text.strip()
    return f"{top}\n\n{rest}".rstrip() + "\n" if rest else top + "\n"


def set_section_above_outline(body: str, owner: str, text: str) -> str:
    """Like :func:`set_section`, but a new section goes just above the map line, under the person's text."""
    if _section_re(owner).search(body):
        return set_section(body, owner, text)
    return add_above_outline(body, section(owner, text))


def remove_section(body: str, owner: str) -> str:
    m = _section_re(owner).search(body)
    if not m:
        return body
    return (body[:m.start()].rstrip() + "\n\n" + body[m.end():].lstrip()).strip() + "\n"


def child_sections(body: str) -> dict[str, str]:
    """``{agent: notes}`` from the ``[child:<agent>]`` sections in *body*."""
    out = {}
    for m in re.finditer(r"^\[child:([A-Za-z0-9_-]+)\][ \t]*$", body, re.MULTILINE):
        text = section_text(body, f"child:{m.group(1)}")
        if text is not None:
            out[m.group(1)] = text
    return out


def _ref_block(parent: str) -> str:
    return f"The prompt '{parent}' that created this node concluded:\n{{{{ ref('{parent}') }}}}"


def previous_last(body: str) -> str:
    """*body* with its previous block moved to the end (``connect`` appends after it)."""
    if PREVIOUS_BLOCK not in body:
        return body
    rest = "\n\n".join(p.strip() for p in body.split(PREVIOUS_BLOCK) if p.strip())
    return f"{rest}\n\n{PREVIOUS_BLOCK}\n"


class Session:
    """pm-code prompts, the coding agents they create, and runs, on a :class:`Workspace`."""

    def __init__(self, workspace: Workspace, progress: Callable[[str, str, str], None] | None = None,
                 **run_kwargs: Any) -> None:
        self.ws = workspace
        #: ``progress(event, node, detail)`` while nodes run: "start", "step", "done".
        self.progress = progress
        #: Extra ``promptmap.run`` arguments for every run (tests pass ``llm_call``).
        self.run_kwargs = run_kwargs
        #: After ``build``: its last round left changes for the next run to pick up.
        self.pending = False

    # -- prompts ------------------------------------------------------------------------

    def prompts(self) -> list[dict]:
        """pm-code prompts: plain prompts that carry the pipeline map."""
        return [n for n in self.ws.nodes() if n["model_type"] not in ("coding_agent", "chat", "template")
                and OUTLINE in self.ws.source(n["name"])]

    def create_prompt(self, name: str, intent: str, folder: str = "") -> None:
        """A new pm-code prompt whose text starts with *intent*."""
        ensure_instructions(self.ws.root)
        self.ws.add_node(name, prompt_body(intent), dict(PROMPT_CONFIG), folder, tag=CHAT_TAG)

    def add_child(self, parent: str, name: str, kind: str, text: str, folder: str = "") -> None:
        """A node the person adds under *parent*: ``kind`` "chat" (a prompt) or "coding".

        Its text sits outside every section, so it is the person's: *parent*'s
        plan never rewrites or drops it.  *folder* is a coding agent's folder.
        """
        if parent not in {n["name"] for n in self.prompts()}:
            raise WorkspaceError(f"'{parent}' is not a pm-code prompt.")
        if kind not in ("chat", "coding"):
            raise WorkspaceError("kind must be 'chat' or 'coding'.")
        if any(n["name"] == name for n in self.ws.nodes()):
            raise WorkspaceError(f"A node named '{name}' already exists.")
        clean = _clean_folder(folder)
        if folder.strip() and (not clean or kind != "coding"):
            raise WorkspaceError("A folder is a relative path inside the project, for a coding agent.")
        where = self.child_folder(parent)
        if kind == "coding":
            body = "\n\n".join([_literal(text), OUTLINE, AS_BUILT_TASK, _ref_block(parent)])
            self.ws.add_coding_agent_node(name, body, folder=where, tag=CODING_TAG)
            if clean:
                self.ws.set_config(name, project=self.project_folder(clean))
        else:
            ensure_instructions(self.ws.root)
            body = "\n\n".join([_literal(text), OUTLINE, _ref_block(parent), PREVIOUS_BLOCK])
            self.ws.add_node(name, body, dict(PROMPT_CONFIG), where, tag=CHAT_TAG)

    def instructions_path(self) -> Path:
        return self.ws.root / INSTRUCTIONS_FILE

    def migrate_chats(self) -> list[str]:
        """Turn chats pm-code 0.2.x wrote into pm-code prompts; the names changed.

        The chat's refinements (stored in the run database) are folded into
        its text, so its intent is kept.  Chats pm-code did not write (no map
        line) are left alone.
        """
        changed = []
        for node in self.ws.nodes():
            name = node["name"]
            if node["model_type"] != "chat":
                continue
            body = split_config(self.ws.source(name))[1]
            if OUTLINE not in body:
                continue
            intent, _, rest = body.partition("\n\n" + OUTLINE)
            refinements = [t["content"].strip() for t in self.ws.chat_history(name)
                           if t.get("role") == "user" and t.get("content", "").strip()]
            if refinements:
                intent = intent.rstrip() + "\n\nRefinements, in order (later ones win):\n" + \
                         "\n".join(f"- {r}" for r in refinements)
            rest = rest.replace("The chat '", "The prompt '")
            new_body = previous_last(f"{intent.strip()}\n\n{OUTLINE}{rest.rstrip()}\n\n{PREVIOUS_BLOCK}")
            self.ws.set_body(name, new_body)
            self.ws.set_config(name, model_type=None, chat_instruction_file=None, chat_instruction=None,
                               **PROMPT_CONFIG)
            changed.append(name)
        return changed

    def tag_files(self) -> list[tuple[str, str]]:
        """Give the files pm-code wrote their tag: ``.chat.prompt`` / ``.coding.prompt``.

        Only the file moves (same name, same text), so nothing re-runs.
        Returns ``[(old path, new path)]`` under the map dir.
        """
        from promptmap.executor.graph import _prompt_name

        map_path = self.ws.root / self.ws.map_dir
        prompts = {n["name"] for n in self.prompts()}
        moved = []
        for node in self.ws.nodes():
            name, path = node["name"], node["path"]
            if name in prompts:
                tag = CHAT_TAG
            elif node["model_type"] == "coding_agent" and OUTLINE in self.ws.source(name):
                tag = CODING_TAG
            else:
                continue
            src = map_path / path
            ext = ".prompt.jinja" if src.name.endswith(".prompt.jinja") else ".prompt"
            dst = src.with_name(f"{name}.{tag}{ext}")
            if src == dst or dst.exists() or _prompt_name(dst) != name:
                continue
            src.rename(dst)
            moved.append((path, dst.relative_to(map_path).as_posix()))
        return moved

    # -- what an output calls -------------------------------------------------------------

    def child_folder(self, prompt: str) -> str:
        path = PurePosixPath(self._node(prompt)["path"])
        parent = "" if str(path.parent) == "." else str(path.parent)
        return f"{parent}/{prompt}" if parent else prompt

    def children(self, prompt: str) -> list[dict]:
        """Nodes this prompt created: in its folder and ref()ing it."""
        folder = self.child_folder(prompt) + "/"
        return [n for n in self.ws.nodes(folder)
                if prompt in n["depends_on"] and n["path"].count("/") == folder.count("/")]

    def apply(self, prompt: str) -> tuple[list[tuple[Call, str]], Plan]:
        """Call the pm tools named in *prompt*'s output.

        Nodes are created first, so connect can name them.  Returns
        ``[(call, "created" | "updated" | "exists" | "unchanged" | "connected" | "continues code" | "skipped: why")]``.
        A node that exists keeps the person's edits: a changed task replaces only this
        prompt's ``[prompt]`` section ("updated").
        """
        plan = parse_plan(self.ws.output(prompt) or "")
        order = {"coding_agent": 0, "prompt": 0, "connect": 1}
        done = []
        for call in sorted(plan.calls, key=lambda c: order[c.tool]):
            try:
                done.append((call, self._apply_one(prompt, call)))
            except WorkspaceError as exc:
                done.append((call, f"skipped: {exc}"))
        done += self._chain_shared_folders(plan)
        listed = {c.name for c in plan.calls if c.tool != "connect"}
        if listed:  # an empty or failed answer drops nothing
            for node in self.children(prompt):
                if node["name"] in listed:
                    continue
                body = split_config(self.ws.source(node["name"]))[1]
                if section_text(body, prompt) is None:
                    continue  # the person's node, not this prompt's
                kind = "coding_agent" if node["model_type"] == "coding_agent" else "prompt"
                self.drop(node["name"])
                done.append((Call(kind, node["name"]), "dropped"))
        return done, plan

    def project_folder(self, folder: str) -> str:
        """An agent's ``project=`` for *folder* (in the code folder; one that starts with it is kept)."""
        code = self.ws._project_path()
        if not folder:
            return code
        if code == "." or folder == code or folder.startswith(code + "/"):
            return folder
        return f"{code}/{folder}"

    def _chain_shared_folders(self, plan: Plan) -> list[tuple[Call, str]]:
        """Coding agents in one folder continue each other, in heading order: a -> b -> c.

        An agent the output connects to another coding agent keeps that connection.
        Returns ``[(connect call, "chained" | "unchained")]`` for what changed.
        """
        c = self.ws.construct()

        def is_agent(name: str) -> bool:
            return name in c.models and c.get_config(name).get("model_type") == "coding_agent"

        agents = [call.name for call in plan.calls if call.tool == "coding_agent" and is_agent(call.name)]
        explicit = {call.target for call in plan.calls
                    if call.tool == "connect" and is_agent(call.name) and is_agent(call.target)}
        groups: dict[str, list[str]] = {}
        for name in agents:
            groups.setdefault(c.get_config(name).get("project") or "", []).append(name)
        want = {}
        for names in groups.values():
            for i, name in enumerate(names):
                if name not in explicit:
                    want[name] = names[i - 1] if i else None
        # Unset first, so a reordered chain never makes a cycle on the way.
        done = []
        for name, up in want.items():
            have = c.get_config(name).get("inherit_coding_folder")
            if have and have != up and (up is not None or have in agents):
                self.ws.set_config(name, inherit_coding_folder=None)
                if up is None:
                    done.append((Call("connect", have, target=name), "unchained"))
        c = self.ws.construct()
        for name, up in want.items():
            if up and c.get_config(name).get("inherit_coding_folder") != up:
                try:
                    self.ws.connect(up, name, as_folder=True)
                    done.append((Call("connect", up, target=name), "chained"))
                except WorkspaceError as exc:
                    done.append((Call("connect", up, target=name), f"skipped: {exc}"))
        return done

    def drop(self, name: str) -> list[str]:
        """Move *name*'s file and its folder of children to ``.promptmap/dropped/``.

        Nodes left that read a dropped node stop reading it.  Returns the
        dropped node names.  Code the agents wrote stays in the code folder.
        """
        import shutil

        map_path = self.ws.root / self.ws.map_dir
        node = self._node(name)
        folder = self.child_folder(name)
        gone = [name] + [n["name"] for n in self.ws.nodes(folder + "/")]
        archive = self.ws.root / ".promptmap" / "dropped"
        for rel in [node["path"], folder]:
            src = map_path / rel
            if not src.exists():
                continue
            dst = archive / rel
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        for left in self.ws.nodes():
            reads = [g for g in gone if g in left["depends_on"]]
            if reads:
                self._unread(left["name"], reads)
        return gone

    def _unread(self, name: str, gone: list[str]) -> None:
        """Remove what *name* reads from the *gone* nodes: connect blocks, inherited code, sections."""
        c = self.ws.construct()
        if c.get_config(name).get("inherit_coding_folder") in gone:
            self.ws.set_config(name, inherit_coding_folder=None)
        body = split_config(self.ws.source(name))[1]
        for g in gone:
            body = re.sub(rf"\n*Input from {re.escape(g)}:\n\{{\{{ ref\('{re.escape(g)}(\.output)?'\) \}}\}}\n?",
                          "\n", body)
            body = remove_section(body, f"child:{g}")
        self.ws.set_body(name, body)

    def _apply_one(self, prompt: str, call: Call) -> str:
        if call.tool == "connect":
            if call.target == prompt:
                raise WorkspaceError(f"an output cannot change its own prompt; edit {self.path(prompt)}.")
            up, down = self._node(call.name), self._node(call.target)
            if up["model_type"] == down["model_type"] == "coding_agent":
                # Code builds on code: the downstream agent starts from the upstream's tree.
                inherits = self.ws.construct().get_config(call.target).get("inherit_coding_folder")
                if inherits == call.name:
                    return "unchanged"
                if inherits:
                    raise WorkspaceError(f"'{call.target}' already continues '{inherits}'s code; "
                                         "a coding agent continues one other.")
                self.ws.connect(call.name, call.target, as_folder=True)
                return "continues code"
            if call.name in down["depends_on"]:
                return "unchanged"
            self.ws.connect(call.name, call.target)
            body = split_config(self.ws.source(call.target))[1]
            if PREVIOUS_BLOCK in body:
                self.ws.set_body(call.target, previous_last(body))
            return "connected"

        is_agent = call.tool == "coding_agent"
        body = coding_agent_body(call.text, prompt) if is_agent else prompt_body(call.text, prompt)
        kind = "coding_agent" if is_agent else "prompt"
        mine = {n["name"]: n for n in self.children(prompt)}
        if call.name in mine:
            # The file is the person's to edit: a changed task replaces only this prompt's section.
            existing_kind = "coding_agent" if mine[call.name]["model_type"] == "coding_agent" else "prompt"
            if existing_kind != kind:
                raise WorkspaceError(f"it exists as a {existing_kind}")
            status = "exists"
            if is_agent:
                project = self.project_folder(call.folder)
                if self.ws.construct().get_config(call.name).get("project") != project:
                    self.ws.set_config(call.name, project=project)
                    status = "updated"
            body = split_config(self.ws.source(call.name))[1]
            if " ".join((section_text(body, prompt) or "").split()) != " ".join(call.text.split()):
                self.ws.set_body(call.name, set_section(body, prompt, call.text))
                status = "updated"
            return status
        existing = {n["name"]: n for n in self.ws.nodes()}
        if call.name in existing:
            raise WorkspaceError(f"'{call.name}' already exists at {existing[call.name]['path']}")
        folder = self.child_folder(prompt)
        if is_agent:
            self.ws.add_coding_agent_node(call.name, body, folder=folder, tag=CODING_TAG)
            if call.folder:
                self.ws.set_config(call.name, project=self.project_folder(call.folder))
        else:
            ensure_instructions(self.ws.root)
            self.ws.add_node(call.name, body, dict(PROMPT_CONFIG), folder, tag=CHAT_TAG)
        return "created"

    # -- running ---------------------------------------------------------------------------

    def run(self, names: list[str] | None = None) -> dict[str, Any]:
        """Run *names* (and their upstream), or every node, reporting progress."""
        return self._run(names)

    def build(self, rounds: int = 1, report: Callable[[int, list[tuple[str, Call, str]], Any], None] | None = None
              ) -> int:
        """Run everything and apply every prompt's pm tool calls, *rounds* times at most.

        One round (the default) runs each prompt, applies its pm tool calls, runs the
        nodes they feed, then passes the as-built notes up into the prompts above: the
        next run (or round) revises the plan against them.  More rounds repeat that
        until nothing changes.  Unchanged nodes are cache hits, so each round runs only
        what is new.  ``report(round, [(prompt, call, status)], results)`` after each
        round.  Returns the number of rounds run; ``self.pending`` is True when the
        last round left changes (notes passed up, nodes changed) for a next run.
        """
        self.pending = False
        for i in range(1, rounds + 1):
            ensure_instructions(self.ws.root)
            applied = []
            # Each prompt runs and applies before the nodes it feeds run, so a child
            # sees a changed task in its chat on its first run, not on a second one.
            for name in self._prompts_in_order():
                self._run([name])
                for call, status in self.apply(name)[0]:
                    applied.append((name, call, status))
            results = self._run(None)
            notes = self.pass_up_as_built()
            if report:
                report(i, applied, results)
            changed = [s for _, _, s in applied if s in ("created", "updated", "connected", "continues code",
                                                         "dropped", "chained", "unchained")]
            self.pending = bool(changed or notes)
            if not self.pending:
                return i
        return rounds

    # -- as-built notes ---------------------------------------------------------------------

    def as_built(self, name: str) -> str | None:
        """The ``as-built.md`` coding agent *name* wrote on its last successful run, or None."""
        import json

        from promptmap.files import ENVELOPE_PREFIX

        row = self.ws._storage().get_latest_output(name)
        if row is None:
            return None
        text = row["llm_output_validated"] or row["llm_output"] or ""
        if text.startswith(ENVELOPE_PREFIX):
            text = text[len(ENVELOPE_PREFIX):]
        try:
            value = json.loads(text)
        except ValueError:
            return None
        changes = value.get("changes") if isinstance(value, dict) else None
        note = (changes or {}).get(AS_BUILT_FILE)
        return note.strip() or None if isinstance(note, str) else None

    def pass_up_as_built(self) -> list[str]:
        """Copy as-built notes into the prompts above, bottom up; the prompts whose notes changed.

        A prompt gets a ``[child:<agent>]`` section per coding agent below it: its own
        agents' ``as-built.md``, and the sections its child prompts hold.
        """
        changed = []
        for prompt in reversed(self._prompts_in_order()):
            notes: dict[str, str] = {}
            for child in self.children(prompt):
                if child["model_type"] == "coding_agent":
                    note = self.as_built(child["name"])
                    if note:
                        notes[child["name"]] = note
                else:
                    notes.update(child_sections(split_config(self.ws.source(child["name"]))[1]))
            body = split_config(self.ws.source(prompt))[1]
            new = body
            for agent, note in sorted(notes.items()):
                if section_text(new, f"child:{agent}") != note:
                    new = set_section_above_outline(new, f"child:{agent}", note)
            for agent in child_sections(new):
                if agent not in notes:
                    new = remove_section(new, f"child:{agent}")
            if new != body:
                self.ws.set_body(prompt, new)
                changed.append(prompt)
        return changed

    # -- steering (for a chat front end) ------------------------------------------------------

    def note(self, name: str, text: str) -> None:
        """Add the person's *text* to *name*, outside every section: it wins over the parent's task."""
        body = split_config(self.ws.source(name))[1]
        self.ws.set_body(name, add_above_outline(body, _literal(text)))

    def affected(self, name: str) -> list[str]:
        """*name* and every node downstream of it: what reruns when *name* changes, upstream first."""
        from graphlib import TopologicalSorter

        nodes = self.ws.nodes()
        hit = {name}
        order = list(TopologicalSorter({n["name"]: n["depends_on"] for n in nodes}).static_order())
        deps = {n["name"]: n["depends_on"] for n in nodes}
        for n in order:
            if any(d in hit for d in deps.get(n, [])):
                hit.add(n)
        return [n for n in order if n in hit]

    # -- the map ----------------------------------------------------------------------------

    def outline(self, here: str | None = None) -> str:
        """The bullet map: the whole pipeline, with *here* marked ``[you are here]``."""
        from promptmap.org_outline import org_outline
        from promptmap.template_functions import TemplateContext

        c = self.ws.construct()
        if not c.models:
            return ""
        return org_outline(TemplateContext(model=here or "", specs=c.specs()))

    def path(self, name: str) -> str:
        """The node's file, relative to the project root."""
        return f"{self.ws.map_dir}/{self._node(name)['path']}"

    # -- helpers -------------------------------------------------------------------------------

    def _prompts_in_order(self) -> list[str]:
        """pm-code prompts, upstream first."""
        from graphlib import TopologicalSorter

        prompts = {n["name"] for n in self.prompts()}
        order = TopologicalSorter({n["name"]: n["depends_on"] for n in self.ws.nodes()}).static_order()
        return [name for name in order if name in prompts]

    def _node(self, name: str) -> dict:
        for n in self.ws.nodes():
            if n["name"] == name:
                return n
        raise WorkspaceError(f"No node named '{name}'.")

    def _run(self, select: list[str] | None, **kwargs: Any) -> dict[str, Any]:
        ensure_instructions(self.ws.root)
        promptfiles = {**self.ws.construct().run_promptfiles(), INSTRUCTIONS_PROMPTFILE: INSTRUCTIONS_FILE}
        kwargs = {"promptfiles": promptfiles, "cache_check": cache_check, **self.run_kwargs, **kwargs}
        if self.progress is None:
            return self.ws.run(select, **kwargs)
        from promptmap.model_types import progress_listener

        report = self.progress

        def done(result) -> None:
            detail = result.status + (" (cached)" if getattr(result, "cached", False) else "")
            if result.status == "error" and result.error:
                detail += f": {' '.join(str(result.error).split())[:120]}"
            report("done", result.model_name, detail)

        token = progress_listener.set(
            lambda node, step, total: report("step", node, f"{step}/{total}" if total else str(step)))
        try:
            return self.ws.run(select, on_model_start=lambda node: report("start", node, ""),
                               on_model_done=done, **kwargs)
        finally:
            progress_listener.reset(token)
