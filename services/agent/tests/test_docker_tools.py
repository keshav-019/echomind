import shutil

import pytest

from app.tools.docker_tools import (
    DockerComposeDownArgs,
    DockerComposeUpArgs,
    DockerInspectLogsArgs,
    DockerListContainersArgs,
    docker_compose_down,
    docker_compose_up,
    docker_inspect_logs,
    docker_list_containers,
)

# This machine doesn't have the docker CLI on PATH. These tools should fail
# gracefully in that case rather than raising -- which is exactly what's
# asserted here. Where docker *is* available, the calls will genuinely run
# (list/logs succeed trivially; compose up/down need a real docker-compose.yml
# and are still expected to return a ToolResult either way).
DOCKER_AVAILABLE = shutil.which("docker") is not None


async def test_list_containers_does_not_raise():
    result = await docker_list_containers(DockerListContainersArgs())
    assert result.output


async def test_inspect_logs_does_not_raise():
    result = await docker_inspect_logs(DockerInspectLogsArgs(container="nonexistent-container"))
    assert result.output


async def test_compose_up_missing_directory():
    result = await docker_compose_up(DockerComposeUpArgs(working_directory="definitely-missing-dir-xyz"))
    assert not result.success


async def test_compose_down_missing_directory():
    result = await docker_compose_down(DockerComposeDownArgs(working_directory="definitely-missing-dir-xyz"))
    assert not result.success


@pytest.mark.skipif(DOCKER_AVAILABLE, reason="docker is on PATH; this asserts the not-found path specifically")
async def test_list_containers_reports_missing_docker_clearly():
    result = await docker_list_containers(DockerListContainersArgs())
    assert not result.success
    assert "docker" in result.output.lower()
