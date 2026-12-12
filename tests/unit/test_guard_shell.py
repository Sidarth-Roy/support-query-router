import importlib.util
import json
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "guard_shell.py"
spec = importlib.util.spec_from_file_location("guard_shell", HOOK)
assert spec and spec.loader
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


@pytest.mark.parametrize(
    "command",
    [
        "cat .env",
        "type .env",
        "Get-Content .env.local",
        "python -c \"open('.env').read()\"",
        "grep KEY ./.env.production",
        "cat ~/.kaggle/kaggle.json",
        "cat .dvc/config.local",
        "gh pr merge 12 --squash",
        "gh api -X PUT repos/o/r/pulls/3/merge",
        "terraform -chdir=infra destroy",
        "terraform apply -destroy -auto-approve",
        "tofu destroy",
        "cat terraform.tfstate",
    ],
)
def test_blocks_secret_and_gate_commands(command: str) -> None:
    assert guard.reason_to_block(command) is not None
    payload = json.dumps({"tool_input": {"command": command}})
    assert guard.main(payload) == 2


@pytest.mark.parametrize(
    "command",
    [
        "task test",
        "uv run pytest -q",
        "cat .env.example",
        "git diff --stat",
        "uv add python-dotenv",
        "terraform plan",
        "gh pr create --fill",
        "git merge --no-ff ticket/T-101",
    ],
)
def test_allows_normal_commands(command: str) -> None:
    assert guard.reason_to_block(command) is None
    assert guard.main(json.dumps({"tool_input": {"command": command}})) == 0


@pytest.mark.parametrize("stdin", ["garbage", "[1]", "{}", json.dumps({"tool_input": {}})])
def test_malformed_input_is_allowed(stdin: str) -> None:
    assert guard.main(stdin) == 0
