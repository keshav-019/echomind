import pytest

import app.memory.preferences as preferences_module
import app.memory.semantic as semantic_module
from app.memory.preferences import PreferencesStore
from app.memory.semantic import SemanticMemory
from app.tools.memory_tools import (
    EmptyArgs,
    RecallArgs,
    RememberArgs,
    SetPreferenceArgs,
    memory_get_preferences,
    memory_recall,
    memory_remember,
    memory_set_preference,
)


@pytest.fixture(autouse=True)
def fresh_preferences_store(tmp_path):
    preferences_module._store = PreferencesStore(tmp_path / "preferences.json")
    yield
    preferences_module._store = None


@pytest.fixture(autouse=True)
def fresh_semantic_memory(tmp_path):
    instance = SemanticMemory(tmp_path / "memory.db")
    semantic_module._memory = instance
    yield
    instance.close()
    semantic_module._memory = None


async def test_set_and_get_preferences_roundtrip():
    result = await memory_set_preference(SetPreferenceArgs(key="preferred_editor", value="vscode"))
    assert result.success

    result = await memory_get_preferences(EmptyArgs())
    assert result.success
    assert result.data["preferences"] == {"preferred_editor": "vscode"}


async def test_get_preferences_when_empty():
    result = await memory_get_preferences(EmptyArgs())
    assert result.success
    assert result.data["preferences"] == {}


@pytest.mark.timeout(60)
async def test_remember_then_recall_through_tools():
    remember_result = await memory_remember(RememberArgs(text="The user prefers VS Code as their editor."))
    assert remember_result.success

    recall_result = await memory_recall(RecallArgs(query="What editor does the user like?"))
    assert recall_result.success
    assert "VS Code" in recall_result.output
