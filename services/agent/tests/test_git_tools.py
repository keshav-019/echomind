import subprocess

import pytest

from app.tools.git_tools import (
    GitCommitArgs,
    GitCreateBranchArgs,
    GitDiffArgs,
    GitRestoreArgs,
    GitStageFilesArgs,
    GitStatusArgs,
    git_commit,
    git_create_branch,
    git_diff,
    git_restore,
    git_stage_files,
    git_status,
)


@pytest.fixture
def git_repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "file.txt").write_text("hello\n")
    subprocess.run(["git", "add", "file.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)
    return tmp_path


async def test_git_status_reports_branch_line(git_repo):
    result = await git_status(GitStatusArgs(working_directory=str(git_repo)))
    assert result.success
    assert result.output.strip().startswith("##")


async def test_git_status_shows_untracked_file(git_repo):
    (git_repo / "new.txt").write_text("new")
    result = await git_status(GitStatusArgs(working_directory=str(git_repo)))
    assert "new.txt" in result.output


async def test_git_diff_shows_unstaged_change(git_repo):
    (git_repo / "file.txt").write_text("changed\n")
    result = await git_diff(GitDiffArgs(working_directory=str(git_repo)))
    assert result.success
    assert "changed" in result.output


async def test_git_create_branch(git_repo):
    result = await git_create_branch(GitCreateBranchArgs(working_directory=str(git_repo), branch_name="feature/test"))
    assert result.success


async def test_git_create_branch_rejects_flag_like_name(git_repo):
    result = await git_create_branch(
        GitCreateBranchArgs(working_directory=str(git_repo), branch_name="--upload-pack=evil")
    )
    assert not result.success
    assert "Invalid branch name" in result.output


async def test_git_stage_and_commit(git_repo):
    (git_repo / "new.txt").write_text("new")

    stage_result = await git_stage_files(GitStageFilesArgs(working_directory=str(git_repo), paths=["new.txt"]))
    assert stage_result.success

    commit_result = await git_commit(GitCommitArgs(working_directory=str(git_repo), message="add new.txt"))
    assert commit_result.success

    status_result = await git_status(GitStatusArgs(working_directory=str(git_repo)))
    lines = [line for line in status_result.output.strip().splitlines() if line]
    assert len(lines) == 1  # only the branch line: working tree is clean


async def test_git_restore_discards_working_tree_change(git_repo):
    (git_repo / "file.txt").write_text("dirty\n")

    result = await git_restore(GitRestoreArgs(working_directory=str(git_repo), paths=["file.txt"]))

    assert result.success
    assert (git_repo / "file.txt").read_text() == "hello\n"


async def test_git_restore_staged_only_unstages(git_repo):
    (git_repo / "file.txt").write_text("dirty\n")
    subprocess.run(["git", "add", "file.txt"], cwd=git_repo, check=True)

    result = await git_restore(GitRestoreArgs(working_directory=str(git_repo), paths=["file.txt"], staged=True))

    assert result.success
    assert (git_repo / "file.txt").read_text() == "dirty\n"  # working tree change kept, just unstaged
