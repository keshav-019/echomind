from __future__ import annotations

import re

from pydantic import BaseModel, Field

from ._process import resolve_cwd, run_argv
from .registry import ToolResult, tool

BRANCH_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")


def _validate_branch_name(name: str) -> str | None:
    if not name or not BRANCH_NAME_PATTERN.match(name) or name.startswith("-"):
        return f"Invalid branch name: {name!r}"
    return None


class GitStatusArgs(BaseModel):
    working_directory: str = Field(description="Path to the git repository")


@tool(
    name="git.status",
    description="Show the working tree status (porcelain format, with branch info).",
    args_model=GitStatusArgs,
)
async def git_status(args: GitStatusArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)
    return await run_argv("git", ["status", "--porcelain=v1", "--branch"], cwd, timeout_seconds=30)


class GitDiffArgs(BaseModel):
    working_directory: str = Field(description="Path to the git repository")
    staged: bool = Field(default=False, description="Show staged changes instead of the working tree")
    path: str | None = Field(default=None, description="Limit the diff to this file or directory")


@tool(
    name="git.diff",
    description="Show changes between the working tree/index and the last commit.",
    args_model=GitDiffArgs,
)
async def git_diff(args: GitDiffArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    cmd_args = ["diff"]
    if args.staged:
        cmd_args.append("--staged")
    if args.path:
        cmd_args.extend(["--", args.path])

    return await run_argv("git", cmd_args, cwd, timeout_seconds=30)


class GitCreateBranchArgs(BaseModel):
    working_directory: str = Field(description="Path to the git repository")
    branch_name: str = Field(description="Name of the new branch to create and check out")


@tool(
    name="git.create_branch",
    description="Create and check out a new branch.",
    args_model=GitCreateBranchArgs,
)
async def git_create_branch(args: GitCreateBranchArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    invalid = _validate_branch_name(args.branch_name)
    if invalid:
        return ToolResult(success=False, output=invalid)

    return await run_argv("git", ["checkout", "-b", args.branch_name], cwd, timeout_seconds=30)


class GitStageFilesArgs(BaseModel):
    working_directory: str = Field(description="Path to the git repository")
    paths: list[str] = Field(min_length=1, description="Files or directories to stage")


@tool(
    name="git.stage_files",
    description="Stage files for the next commit.",
    args_model=GitStageFilesArgs,
)
async def git_stage_files(args: GitStageFilesArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    return await run_argv("git", ["add", "--", *args.paths], cwd, timeout_seconds=30)


class GitCommitArgs(BaseModel):
    working_directory: str = Field(description="Path to the git repository")
    message: str = Field(min_length=1, description="Commit message")


@tool(
    name="git.commit",
    description="Commit the currently staged changes.",
    args_model=GitCommitArgs,
)
async def git_commit(args: GitCommitArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    return await run_argv("git", ["commit", "-m", args.message], cwd, timeout_seconds=30)


class GitRestoreArgs(BaseModel):
    working_directory: str = Field(description="Path to the git repository")
    paths: list[str] = Field(min_length=1, description="Files or directories to restore")
    staged: bool = Field(default=False, description="Unstage instead of discarding working-tree changes")


@tool(
    name="git.restore",
    description=(
        "Restore files. With staged=false this discards uncommitted working-tree changes "
        "permanently — there is no undo. With staged=true it only unstages files."
    ),
    args_model=GitRestoreArgs,
    reversible=False,
)
async def git_restore(args: GitRestoreArgs) -> ToolResult:
    cwd, error = resolve_cwd(args.working_directory)
    if error:
        return ToolResult(success=False, output=error)

    cmd_args = ["restore"]
    if args.staged:
        cmd_args.append("--staged")
    cmd_args.extend(["--", *args.paths])

    return await run_argv("git", cmd_args, cwd, timeout_seconds=30)
