from app.memory.workspaces import WorkspacesStore


def test_save_list_get_delete_roundtrip(tmp_path):
    store = WorkspacesStore(tmp_path / "workspaces.json")

    store.save(
        "CareerOS",
        "Full dev stack",
        ["C:/projects/careeros"],
        [{"tool": "application.open", "arguments": {"application": "Code"}}],
    )

    assert store.list() == ["CareerOS"]
    workspace = store.get("CareerOS")
    assert workspace["description"] == "Full dev stack"
    assert workspace["project_paths"] == ["C:/projects/careeros"]
    assert workspace["steps"] == [{"tool": "application.open", "arguments": {"application": "Code"}}]

    assert store.delete("CareerOS") is True
    assert store.delete("CareerOS") is False
    assert store.list() == []


def test_get_missing_workspace_returns_none(tmp_path):
    store = WorkspacesStore(tmp_path / "workspaces.json")
    assert store.get("does-not-exist") is None


def test_save_persists_across_instances(tmp_path):
    path = tmp_path / "workspaces.json"
    WorkspacesStore(path).save("solo", "", [], [{"tool": "system.info", "arguments": {}}])

    reloaded = WorkspacesStore(path)
    assert reloaded.list() == ["solo"]
