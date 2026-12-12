"""``org_outline()`` — declarative bullet tree of where this model sits in the pipeline."""

from __future__ import annotations

from promptmap.template_functions import TemplateContext, template_function

YOU_ARE_HERE = "[you are here]"
ON_YOUR_PATH = "[on your path]"


@template_function("org_outline")
def org_outline(
    ctx: TemplateContext,
    up: int | None = None,
    down: int | None = None,
    zoom: int | None = None,
    lines: int = 0,
    used_by: bool = True,
) -> str:
    dag, me = ctx.dag, ctx.model
    if me not in dag:
        return ""

    height: dict[str, int] = {}
    for node in reversed(dag.topological_sort()):
        height[node] = max((height[c] + 1 for c in dag.successors(node)), default=0)
    order = {n: i for i, n in enumerate(dag.lexicographical_topological_sort())}

    def closest(consumers):
        return max(consumers, key=lambda c: (height[c], -order[c]))

    shown = _window(dag, me, up, down)
    path: set[str] = set()
    if zoom is not None and zoom > 0:
        overview = {n for n in dag if height[n] < zoom}
        node = me
        while (consumers := list(dag.successors(node))):
            node = closest(consumers)
            if node not in shown and node not in overview:
                path.add(node)
        shown |= overview | path

    children: dict[str | None, list[str]] = {}
    for node in shown:
        consumers = [c for c in dag.successors(node) if c in shown]
        children.setdefault(closest(consumers) if consumers else None, []).append(node)
    for kids in children.values():
        kids.sort(key=order.__getitem__)

    out: list[str] = []

    def walk(node: str, level: int) -> None:
        notes = []
        refs = set(dag.predecessors(node))
        implied = set().union(*(dag.ancestors(r) for r in refs))
        extra = sorted(refs - implied - set(children.get(node, [])), key=order.get)
        if extra:
            notes.append(f"also refs {', '.join(extra)}")
        hidden = {c for c in dag.successors(node) if c not in shown} if level == 0 and used_by else set()
        downstream = set().union(*(dag.descendants(c) for c in hidden))
        users = sorted(hidden - downstream, key=order.get)
        if users:
            notes.append(f"used by {', '.join(users)}")

        label = node + (f" ({'; '.join(notes)})" if notes else "")
        if node == me:
            label += f" {YOU_ARE_HERE}"
        elif node in path:
            label += f" {ON_YOUR_PATH}"
        out.append(("  " * (level - 1) + "- " if level else "") + label)
        for line in ctx.body_lines(node, lines):
            out.append("  " * max(level, 1) + line)
        for child in children.get(node, []):
            walk(child, level + 1)

    for top in children.get(None, []):
        walk(top, 0)
    return "\n".join(out)


def _window(dag, me: str, up: int | None, down: int | None) -> set[str]:
    if up is None and down is None:
        return set(dag.nodes)
    above = {me: 0}
    frontier = {me}
    k = 0
    while frontier and (up is None or k < up):
        k += 1
        frontier = {c for n in frontier for c in dag.successors(n)} - above.keys()
        above.update((c, k) for c in frontier)

    shown = set(above)
    for top, k in above.items():
        reach = None if down is None else k + down
        frontier, d = {top}, 0
        while frontier and (reach is None or d < reach):
            d += 1
            frontier = {p for n in frontier for p in dag.predecessors(n)} - shown
            shown |= frontier
    return shown
