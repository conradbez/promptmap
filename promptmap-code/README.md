# promptmap-code (`pm-code`)

A terminal tool for building software as a [promptmap](https://pypi.org/project/promptmap/)
pipeline. You give one instruction. It becomes a `.prompt` file, and that prompt's output
creates the next nodes: 1 to 5 coding agents, and more prompts for parts that are still
open. pm-code runs them, applies what their outputs ask for, and repeats until nothing changes.

```bash
pip install "promptmap[code]"                          # or: pip install promptmap-code
pm-code "a tiny python todo CLI" -m anthropic/claude-sonnet-5-5   # writes map/plan.chat.prompt, builds
pm-code                                                # edit files in map/, then build again
```

For now there is no chat and no editing commands: every change is an edit to a file. A
chat front end that writes those edits for you, like the outliner and mind map in
`prompt-build-tool-dnd`, is planned.

## Why pm-code

pm-code is for building a whole app from scratch. One instruction to one coding agent
is a one-shot: if the result is wrong, you rewrite the prompt and start over, and the
agent's plan is hidden in its context. pm-code keeps the plan as a tree of files that
you can read, steer and rerun, the same idea as [promptmap's motivation](../motivation.md):
never erase the working, build on it.

- **You state the outcome.** The top prompt holds what you want, not how to build it.
- **Prompts break it down.** Each prompt splits its part into smaller prompts, until a
  part is small enough for one agent to build.
- **Coding agents write the code.** The leaves are promptmap `coding_agent` nodes, with
  everything they already do: their own folder, chaining, warm starts. Each one writes
  `as-built.md`, and pm-code passes it up, so the plan is revised against what exists.
- **Steer from the top.** Edit the top prompt and run again. It revises its plan: adds
  nodes, rewrites its own section (`[plan] ... [/plan]`) in nodes it already made, and
  drops nodes the plan no longer needs. Only nodes whose task changed rerun, and they
  revise their last answer or change set instead of starting over.
- **Steer any level.** Write in any lower prompt, outside the parent's section. Your
  text wins over the parent's, and only that node and the nodes below it rerun.
- **It knows when it is done.** A build stops when a run changes no output and adds no
  node, or after `--rounds`. Running again with no edits calls no model.

The result: a large build stays a set of small, readable files, and a change costs
only the part of the tree it touches.

## How it works

1. `pm-code "<instruction>"` writes `map/plan.chat.prompt` (`--name` picks another name).
2. pm-code runs the pipeline. A prompt's output can end with **pm tool** headings:

   ```markdown
   ### coding_agent: build_cli (cli)
   Create todo.py with add, list and done commands.

   ### prompt: storage
   Decide how tasks are stored.

   ### connect: storage -> build_cli
   ```

3. pm-code creates those nodes in the prompt's folder (`map/plan/build_cli.coding.prompt`, ...),
   each `ref()`ing the prompt, with the task in a `[plan] ... [/plan]` section, and runs again.
   When `plan` later writes a different task for a node that exists, only its `[plan]`
   section is replaced; your edits outside it stay. The node reruns because its input
   changed: a prompt sees its previous input and output, a coding agent warm-starts from
   its last change set. A node `plan` no longer lists is dropped: its file and its
   children move to `.promptmap/dropped/`, so your edits can be restored. An answer
   with no pm tool calls drops nothing.
4. Every coding agent writes `as-built.md` at the root of its code folder. After each
   round pm-code copies it into the prompt above as a `[child:<agent>] ... [/child:<agent>]`
   section, and each prompt passes on the sections it holds, so the top prompt sees every
   agent's notes. The prompt reruns and revises its plan against them.
5. `(cli)` after a coding agent's name is its folder in the code folder (`src/cli`);
   without one it writes the whole code folder. Agents in different folders run at the
   same time. Agents of one output that share a folder are chained in heading order
   (`inherit_coding_folder`): they run one after another, in a known order, each continuing
   the last one's code. An explicit `connect` between coding agents wins.
6. It stops when a round changes no node and no as-built note, or after `--rounds` (default 5).
7. To refine, edit any `.prompt` file and run `pm-code` again.

## File names

The file name says what a node does:

| File | Node | What it is |
| --- | --- | --- |
| `plan.chat.prompt` | `plan` | a prompt whose output calls pm tools: creates more `.chat.prompt` and `.coding.prompt` files |
| `build_cli.coding.prompt` | `build_cli` | a coding agent: the workers at the bottom that write code |

The tag is not part of the node name (promptmap reads `<name>.<tag>.prompt` as node
`<name>`), so refs stay `{{ ref('plan') }}`. pm-code renames untagged files it wrote on startup.

## A pm-code prompt

A normal promptmap prompt with `warm_start=true`:

```jinja
{{ config(warm_start=true, promptfiles=["pm_code"]) }}
a tiny python todo CLI

Where you are in the pipeline:
{{ org_outline(up=0, used_by=False) }}

{% if previous %}
<previous_input>
{{ previous.prompt.split('<previous_input>')[0] | trim }}
</previous_input>
Your last version (revise it, don't restart):
<previous_output>
{{ previous.output }}
</previous_output>
{% endif %}
```

- **Instructions:** `PM_CODE.md` at the project root, attached as the `pm_code`
  promptfile (`promptfiles.yml` maps it, so plain `promptmap run` works too). pm-code
  writes it when missing, and keeps promptmap's `SKILL.md` in a marked block at its end.
- **previous:** after the first run, the prompt sees its last input and output, so an
  edit revises the answer instead of starting over. The last input is cut at its own
  previous block, so inputs never nest.
- **Caching:** reading `previous` changes every prompt, so pm-code passes a
  `cache_check` that reuses the last answer when the input above the previous block is
  unchanged. Running `pm-code` twice with no edits calls no model.

Coding agents are plain `coding_agent` nodes; edit their files the same way.

## The map

Every node pm-code writes includes `{{ org_outline(up=0, used_by=False) }}`: a bullet
tree of the node and the nodes it was built from, so each prompt and coding agent
knows where it sits. `used_by=False` keeps a prompt unchanged when children are added
to it.

## Defaults

- **Project:** the current directory (`--root`). Nodes go in `map/`, run history in `.promptmap/`.
- **Code:** coding agents write into `./src` (`--code-dir`, `.` for the project root), through their `project=` config key.
- **API keys:** read from the environment and the project's `.env`. A missing key stops pm-code at startup, with the variable's name.
- **Model:** the nodes use `settings.yml`. `--model` writes one when the project has none; else `$PM_CODE_MODEL`.
- **Chats from pm-code 0.2:** turned into pm-code prompts on startup, with their refinements folded into the text.

## Python API

```python
from promptmap.workspace import Workspace
from promptmap_code import Session

s = Session(Workspace("."))
s.create_prompt("plan", "A tiny python todo CLI.")
s.build(rounds=5)          # run, apply pm tool calls, repeat until nothing changes
print(s.ws.output("plan"))
print(s.outline())

s.note("build_cli", "Use click, not argparse.")   # your text, outside the parent's section
print(s.affected("build_cli"))                    # what reruns when it changes
```
