
import base64
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))


def _load_tool_module():
    entry = (
        PROJECT_ROOT
        / "src" / "lollms_client" / "tools_bindings" / "lcp" / "default_tools"
        / "vlm_query" / "TOOLS.py"
    )
    spec = importlib.util.spec_from_file_location("_lcp_vlm_query_look", str(entry))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_png(tmp_path: Path) -> Path:
    """Create a minimal valid 1x1 PNG."""
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    p = tmp_path / "pixel.png"
    p.write_bytes(png)
    return p


def test_look_at_image_attaches_pixels_for_vision_model(tmp_path):
    mod = _load_tool_module()
    img = _make_png(tmp_path)

    visual_client = MagicMock()
    visual_client.has_vision_capability.return_value = True
    # Ensure MagicMock quirk: hasattr(client, "_mock_return_value") is True so
    # code paths use the attribute-based branch consistently.

    env = SimpleNamespace(client=visual_client, workspace_path=str(tmp_path))

    res = mod.tool_look_at_image(image_path=str(img), question="", env=env)

    assert res["success"] is True
    assert "image_b64" in res and res["image_b64"]
    assert res["images"] and res["images"][0] == res["image_b64"]
    assert res["image_media_types"] == ["image/png"]
    # Pixels must NOT be described as "successful inspect" output.
    assert "attached" in res["output"].lower()


def test_look_at_image_falls_back_to_vlm_for_text_model(tmp_path, monkeypatch):
    mod = _load_tool_module()
    img = _make_png(tmp_path)

    text_client = MagicMock()
    text_client.has_vision_capability.return_value = False
    # Master binding has no vision via attribute either.
    text_client.llm.vision_enabled = False

    env = SimpleNamespace(client=text_client, workspace_path=str(tmp_path))

    called = {}

    def fake_inspect(image_path, query, env):
        called["hit"] = True
        return {"success": True, "image_path": image_path, "output": "a description"}

    monkeypatch.setattr(mod, "tool_inspect_image", fake_inspect)

    res = mod.tool_look_at_image(image_path=str(img), question="what is this?", env=env)
    assert called.get("hit") is True
    assert res["success"] is True
    assert res.get("attached_via") == "vlm_text_fallback"


def test_look_at_image_missing_file(tmp_path):
    mod = _load_tool_module()
    env = SimpleNamespace(client=MagicMock(), workspace_path=str(tmp_path))
    res = mod.tool_look_at_image(image_path="nope.png", env=env)
    assert res["success"] is False
    assert "not found" in res["error"]


def test_generalized_collector_finds_images_anywhere_in_result():
    """Every base64 image field anywhere in a tool result must become an image_url block."""
    from lollms_client.lollms_chat_core import inject_tool_images_for_vlm

    png_b64 = base64.b64encode(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
    ).decode("ascii")

    client = MagicMock()
    client.has_vision_capability.return_value = True
    # MagicMock quirk: hasattr(client, "_mock_return_value") is True; our
    # collector reads has_vision_capability() regardless.

    # Image hidden under an arbitrary nested key, plus a second under a list.
    result = {
        "success": True,
        "output": "done",
        "meta": {"nested": {"result_png": png_b64}},
        "frames": [
            {"label": "a", "payload": png_b64},
            {"label": "b", "plot_b64": png_b64},
        ],
    }
    blocks = inject_tool_images_for_vlm(result, client)

    # Dedup collapses the three identical pics into one block.
    assert len(blocks) == 1
    assert blocks[0]["type"] == "image_url"
    assert blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_generalized_collector_handles_data_uri_and_string_lists():
    from lollms_client.lollms_chat_core import inject_tool_images_for_vlm

    png_b64 = base64.b64encode(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
    ).decode("ascii")
    data_uri = f"data:image/png;base64,{png_b64}"

    client = MagicMock()
    client.has_vision_capability.return_value = True

    result = {
        "success": True,
        "images": [data_uri],
    }
    blocks = inject_tool_images_for_vlm(result, client)
    assert len(blocks) == 1
    assert blocks[0]["image_url"]["url"] == data_uri
