"""render.yaml, deploy.yml and rollback.yml stay in line with SPEC R11.1/R11.2 and the app."""

import re
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from support_query_router.serving.app import create_app

ROOT = Path(__file__).resolve().parents[2]
BLUEPRINT = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
WORKFLOWS = ROOT / ".github" / "workflows"
DEPLOY = (WORKFLOWS / "deploy.yml").read_text(encoding="utf-8")
ROLLBACK = (WORKFLOWS / "rollback.yml").read_text(encoding="utf-8")
SECRETS = {"API_KEY", "GROQ_API_KEY"}  # no QDRANT_*: the index is in process (decision 0023)
IMAGE = "ghcr.io/sidarth-roy/support-query-router-api"


def services() -> dict[str, dict]:  # type: ignore[type-arg]
    return {s["name"]: s for s in BLUEPRINT["services"]}


def test_two_free_image_services() -> None:
    assert set(services()) == {"support-query-router-staging", "support-query-router-prod"}
    for svc in services().values():
        assert (svc["type"], svc["runtime"], svc["plan"]) == ("web", "image", "free")
        assert re.fullmatch(rf"{IMAGE}:[0-9a-f]{{40}}", svc["image"]["url"])


def test_same_image_in_both_services() -> None:
    assert len({svc["image"]["url"] for svc in services().values()}) == 1


def test_health_check_path_is_an_app_route() -> None:
    paths = {getattr(r, "path", None) for r in create_app(models={}).routes}
    for svc in services().values():
        assert svc["healthCheckPath"] in paths


def test_secrets_are_never_values_and_are_in_env_example() -> None:
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for svc in services().values():
        env = {v["key"]: v for v in svc["envVars"]}
        assert {k for k, v in env.items() if v.get("sync") is False} == SECRETS
        assert all("value" not in env[k] for k in SECRETS)
        for key in env:
            assert re.search(rf"^{key}=", example, re.M), key
    assert services()["support-query-router-staging"]["envVars"][0]["value"] == "staging"
    assert services()["support-query-router-prod"]["envVars"][0]["value"] == "prod"


def test_deploy_workflow_uses_sha_images_and_no_unpinned_actions() -> None:
    assert IMAGE in DEPLOY
    assert "permissions: {}" in DEPLOY
    assert "environment: production" in DEPLOY and "environment: staging" in DEPLOY
    for ref in re.findall(r"uses:\s*\S+@(\S+)", DEPLOY):
        assert re.fullmatch(r"[0-9a-f]{40}", ref)


def test_production_trigger_matches_release_please_tags() -> None:
    config = yaml.safe_load((ROOT / "release-please-config.json").read_text(encoding="utf-8"))
    tag_prefix = config["packages"]["."]["package-name"] + "-v"  # include-component-in-tag
    assert f'tags: ["{tag_prefix}*"]' in DEPLOY
    assert f"refs/tags/{tag_prefix}" in DEPLOY


@pytest.mark.parametrize("workflow", [DEPLOY, ROLLBACK])
def test_expressions_stay_out_of_scripts(workflow: str) -> None:
    """`${{ }}` only in env:/if: lines, so no input or event field reaches a shell (injection)."""
    for line in workflow.splitlines():
        if "${{" in line:
            assert re.match(r"\s*(if:|[A-Z_]+:)", line), line


@pytest.mark.parametrize("workflow", [DEPLOY, ROLLBACK])
def test_deploy_hook_image_is_always_ours(workflow: str) -> None:
    uses = re.findall(r"imgURL=(\S+)", workflow)
    assert uses and all(u.startswith('$img"') for u in uses)
    assert f"IMAGE: {IMAGE}" in workflow


def test_rollback_is_manual_and_checks_sha_and_hook() -> None:
    spec = yaml.safe_load(ROLLBACK)
    trigger = spec[True]  # PyYAML reads the bare key `on` as True
    assert set(trigger) == {"workflow_dispatch"}
    inputs = trigger["workflow_dispatch"]["inputs"]
    assert inputs["environment"]["options"] == ["staging", "production"]
    assert spec["permissions"] == {}
    jobs = spec["jobs"]
    assert {j["environment"] for j in jobs.values()} == {"staging", "production"}
    for job in jobs.values():
        assert job["if"] == f"inputs.environment == '{job['environment']}'"
        assert job["concurrency"] == f"deploy-{job['environment']}"
        script = job["steps"][-1]["run"]
        assert '[[ "$SHA" =~ ^[0-9a-f]{40}$ ]]' in script
        assert "api\\.render\\.com/deploy/srv-" in script
        assert "uses" not in str(job["steps"])
