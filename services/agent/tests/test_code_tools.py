from app.tools.code_tools import (
    CodeOpenInEditorArgs,
    CodeSearchSymbolArgs,
    code_open_in_editor,
    code_search_symbol,
)


async def test_search_symbol_finds_match_with_line_number(tmp_path):
    (tmp_path / "main.py").write_text("def handle_request():\n    pass\n")
    (tmp_path / "other.py").write_text("def unrelated():\n    pass\n")

    result = await code_search_symbol(CodeSearchSymbolArgs(directory=str(tmp_path), symbol="handle_request"))

    assert result.success
    assert len(result.data["matches"]) == 1
    assert "main.py:1" in result.data["matches"][0]


async def test_search_symbol_skips_ignored_directories(tmp_path):
    ignored_dir = tmp_path / "node_modules"
    ignored_dir.mkdir()
    (ignored_dir / "lib.js").write_text("function target() {}")
    (tmp_path / "app.js").write_text("function target() {}")

    result = await code_search_symbol(CodeSearchSymbolArgs(directory=str(tmp_path), symbol="target"))

    assert result.success
    assert len(result.data["matches"]) == 1
    assert "app.js" in result.data["matches"][0]


async def test_search_symbol_missing_directory():
    result = await code_search_symbol(CodeSearchSymbolArgs(directory="definitely-missing-dir-xyz", symbol="foo"))
    assert not result.success


async def test_open_in_editor_missing_path_fails_gracefully():
    # Deliberately not exercising a real path here: that would actually launch VS Code.
    result = await code_open_in_editor(CodeOpenInEditorArgs(path="definitely-missing-path-xyz"))
    assert not result.success
    assert "not found" in result.output.lower()
