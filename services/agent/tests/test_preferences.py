from pathlib import Path

from app.memory.preferences import PreferencesStore


def test_get_all_on_missing_file_returns_empty(tmp_path):
    store = PreferencesStore(tmp_path / "preferences.json")
    assert store.get_all() == {}


def test_set_then_get_all_roundtrips(tmp_path):
    store = PreferencesStore(tmp_path / "preferences.json")

    store.set("preferred_editor", "vscode")
    store.set("ask_before_installing_packages", True)

    assert store.get_all() == {"preferred_editor": "vscode", "ask_before_installing_packages": True}


def test_set_persists_across_instances(tmp_path):
    path = tmp_path / "preferences.json"
    PreferencesStore(path).set("default_browser", "firefox")

    reloaded = PreferencesStore(path)
    assert reloaded.get_all() == {"default_browser": "firefox"}


def test_corrupt_file_is_treated_as_empty(tmp_path):
    path = tmp_path / "preferences.json"
    path.write_text("not valid json", encoding="utf-8")

    store = PreferencesStore(path)
    assert store.get_all() == {}
