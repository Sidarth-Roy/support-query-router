"""PreToolUse hook for Bash and PowerShell: block commands that touch secrets or skip owner gates.

Permission deny rules match command prefixes, so `cat .env`, `gh api .../merge` or
`terraform -chdir=infra destroy` slip past them. This hook inspects the whole command
string instead. Exit code 2 blocks the tool call and shows the reason to Claude.
"""

from __future__ import annotations

import json
import re
import sys

SECRET_TOKEN = re.compile(r"\.env[\w.\-]*")
ALLOWED_ENV_FILES = {".env.example"}
SECRET_PATTERNS = (
    re.compile(r"\.kaggle", re.IGNORECASE),
    re.compile(r"config\.local", re.IGNORECASE),
    re.compile(r"\.terraform\.d", re.IGNORECASE),
    re.compile(r"\.tfstate", re.IGNORECASE),
    re.compile(r"\.config[/\\]gh\b", re.IGNORECASE),
    re.compile(r"GitHub CLI", re.IGNORECASE),
)
GH_MERGE = re.compile(r"\bgh\b.*\bmerge\b", re.IGNORECASE | re.DOTALL)
TF_DESTROY = re.compile(
    r"\b(terraform|tofu)\b.*(\bdestroy\b|-destroy\b)", re.IGNORECASE | re.DOTALL
)


def reason_to_block(command: str) -> str | None:
    """Return why the command must be blocked, or None if it may run."""
    for token in SECRET_TOKEN.findall(command):
        if token.rstrip(".") not in ALLOWED_ENV_FILES:
            return f"touches a secrets file ({token}); agents never read or write secrets"
    for pattern in SECRET_PATTERNS:
        if pattern.search(command):
            return (
                f"touches a credentials path ({pattern.pattern}); agents never handle credentials"
            )
    if GH_MERGE.search(command):
        return "merging pull requests is an owner gate (CLAUDE.md rule 13)"
    if TF_DESTROY.search(command):
        return "destroying infrastructure is an owner action"
    return None


def main(stdin_text: str) -> int:
    try:
        payload = json.loads(stdin_text)
    except (json.JSONDecodeError, TypeError):
        return 0
    if not isinstance(payload, dict):
        return 0
    tool_input = payload.get("tool_input")
    command = tool_input.get("command") if isinstance(tool_input, dict) else None
    if not isinstance(command, str):
        return 0
    reason = reason_to_block(command)
    if reason is None:
        return 0
    print(f"Blocked by .claude/hooks/guard_shell.py: {reason}.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.stdin.buffer.read().decode("utf-8", errors="replace")))
