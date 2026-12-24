"""Regression tests for GET /api/tools/toolsets/{name}/models active-provider scoping."""
from __future__ import annotations

import asyncio
from unittest.mock import patch

from hermes_cli.web_routers import tools as tools_router


def test_get_toolset_models_returns_current_none_for_inactive_provider():
    rows = [
        {"name": "OpenAI Codex", "image_gen_plugin_name": "openai_codex"},
        {"name": "OpenRouter", "image_gen_plugin_name": "openrouter"},
    ]
    catalogs = {
        "openai_codex": ({"chatgpt-image-2": {"display": "ChatGPT Image 2"}}, "chatgpt-image-2"),
        "openrouter": (
            {
                "openai/gpt-5.4-image-2": {"display": "OpenAI: GPT-5.4 Image 2"},
                "google/gemini-3-pro-image": {"display": "Google: Gemini 3 Pro Image"},
            },
            "openai/gpt-5.4-image-2",
        ),
    }
    config = {"image_gen": {"provider": "openai_codex", "model": "chatgpt-image-2", "use_gateway": False}}

    def fake_find(name, _cfg, provider):
        return next((r for r in rows if r["name"] == provider), rows[0])

    def fake_catalog(_name, plugin, _cfg):
        return catalogs[plugin]

    with (
        patch.object(tools_router, "load_config", return_value=config),
        patch.object(tools_router, "_find_toolset_provider_row", side_effect=fake_find),
        patch.object(tools_router, "_toolset_model_catalog", side_effect=fake_catalog),
    ):
        inactive = asyncio.run(tools_router.get_toolset_models("image_gen", provider="OpenRouter"))
        active = asyncio.run(tools_router.get_toolset_models("image_gen", provider="OpenAI Codex"))

    assert inactive["current"] is None
    assert inactive["default"] == "openai/gpt-5.4-image-2"
    assert active["current"] == "chatgpt-image-2"
    assert active["default"] == "chatgpt-image-2"


def test_web_image_model_selection_updates_existing_openai_override(monkeypatch):
    from contextlib import nullcontext

    from plugins.image_gen import openai

    auto = "gpt-image-2.5-sunburst"
    medium = f"{auto}-medium"
    image = {"provider": "openai", "model": f"{auto}-low", "openai": {"model": medium, "base_url": "https://example.org"}}
    config = {"image_gen": image}
    row = {"name": "OpenAI", "image_gen_plugin_name": "openai"}
    monkeypatch.delenv("OPENAI_IMAGE_MODEL", raising=False)
    with (
        patch.object(tools_router, "load_config", return_value=config),
        patch.object(tools_router, "save_config") as save,
        patch.object(tools_router, "config_write_scope", return_value=nullcontext()),
        patch.object(tools_router, "config_write_allowed_or_409"),
        patch.object(tools_router, "_find_toolset_provider_row", return_value=row),
        patch.object(tools_router, "_toolset_model_catalog", return_value=(openai.MODELS, openai.DEFAULT_MODEL)),
        patch("plugins.image_gen._common.load_image_gen_config", return_value=image),
    ):
        assert openai._resolve_model()[0] == medium
        assert asyncio.run(tools_router.get_toolset_models("image_gen"))["current"] == medium
        choice = tools_router.ToolsetModelSelect(provider="OpenAI", model=auto)
        asyncio.run(tools_router.select_toolset_model("image_gen", choice))
        save.assert_called_once_with(config)
        assert image["model"] == auto
        assert image["openai"] == {"model": auto, "base_url": "https://example.org"}
        assert openai._resolve_model()[0] == auto
        assert asyncio.run(tools_router.get_toolset_models("image_gen"))["current"] == auto
