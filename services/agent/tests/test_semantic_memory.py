import pytest

from app.memory.semantic import SemanticMemory


@pytest.fixture
def memory(tmp_path):
    instance = SemanticMemory(tmp_path / "memory.db")
    yield instance
    instance.close()


@pytest.mark.timeout(60)
async def test_recall_finds_the_most_relevant_note(memory):
    await memory.remember("The user prefers VS Code as their editor.")
    await memory.remember("The user always wants approval before installing packages.")
    await memory.remember("The dev server needs a REDIS_URL environment variable set.")

    results = await memory.recall("What editor does the user like?")

    assert results
    assert "VS Code" in results[0]["text"]


@pytest.mark.timeout(60)
async def test_recall_can_be_scoped_to_a_project(memory):
    await memory.remember("General note not tied to any project.")
    await memory.remember("This project uses pnpm instead of npm.", project_path="C:/projects/foo")
    await memory.remember("Unrelated project needs a .env file.", project_path="C:/projects/bar")

    results = await memory.recall("what package manager", project_path="C:/projects/foo")

    assert len(results) == 1
    assert results[0]["project_path"] == "C:/projects/foo"
    assert "pnpm" in results[0]["text"]


@pytest.mark.timeout(60)
async def test_recall_on_empty_memory_returns_nothing(memory):
    results = await memory.recall("anything")
    assert results == []
