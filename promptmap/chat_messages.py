"""Flatten chat conversations into one prompt for backends that take no messages."""

from __future__ import annotations


def flatten_messages(messages: list[dict]) -> str:
    parts: list[str] = []
    seen_request, follow_ups = False, 0
    for message in messages:
        role, content = message["role"], str(message["content"])
        if role == "system":
            parts.append(content)
        elif role == "user" and not seen_request:
            parts.append(content)
            seen_request = True
        elif role == "assistant":
            parts.append(f"[your earlier reply]\n{content}\n[/your earlier reply]")
        else:
            follow_ups += 1
            parts.append(f"[follow-up {follow_ups}]\n{content}\n[/follow-up {follow_ups}]")
    return "\n\n".join(parts)
