"""Real host filters, pipeline and platform message contracts; no network sends."""

import asyncio
import importlib
import sys
from copy import deepcopy
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiocqhttp import Event as CQEvent
from astrbot.api.message_components import Image, Plain
from astrbot.api.platform import (
    AstrBotMessage,
    MessageMember,
    MessageType,
    PlatformMetadata,
)
from astrbot.core.astrbot_config_mgr import AstrBotConfigManager
from astrbot.core.config.default import DEFAULT_CONFIG
from astrbot.core.config.runtime import MessageConfig, current_message_config
from astrbot.core.pipeline.process_stage.method.star_request import StarRequestSubStage
from astrbot.core.pipeline.waking_check.stage import WakingCheckStage
from astrbot.core.platform.astr_message_event import current_message_event
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
    AiocqhttpMessageEvent,
)
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_platform_adapter import (
    AiocqhttpAdapter,
)
from astrbot.core.platform.sources.qqofficial.qqofficial_message_event import (
    QQOfficialMessageEvent,
)
from astrbot.core.platform.sources.qqofficial.qqofficial_platform_adapter import (
    PatchedC2CMessage,
    PatchedGroupMessage,
    QQOfficialPlatformAdapter,
)
from astrbot.core.platform.sources.qqofficial_webhook.qo_webhook_event import (
    QQOfficialWebhookMessageEvent,
)
from astrbot.core.provider.provider import TTSProvider
from astrbot.core.star.star import star_map
from test_codecs import png

from core.text import decode

package = ModuleType("omnikit_test_plugin")
package.__path__ = [str(Path(__file__).parents[1])]
sys.modules[package.__name__] = package
main = importlib.import_module("omnikit_test_plugin.main")

CLASSES = {
    "aiocqhttp": AiocqhttpMessageEvent,
    "qq_official": QQOfficialMessageEvent,
    "qq_official_webhook": QQOfficialWebhookMessageEvent,
}


def event(text, kind="aiocqhttp", mid="1", images=(), user="100", private=False):
    abm = AstrBotMessage()
    abm.type = MessageType.FRIEND_MESSAGE if private else MessageType.GROUP_MESSAGE
    abm.self_id, abm.group_id = "bot", "" if private else "group"
    abm.session_id = user if private else "group"
    abm.sender = MessageMember(user_id=user, nickname="Fish")
    abm.message_str, abm.message_id = text, mid
    abm.message = [Plain(text)] + list(images)
    if kind in {"qq_official", "qq_official_webhook"}:
        message_class = PatchedC2CMessage if private else PatchedGroupMessage
        abm.raw_message = message_class(
            None,
            mid,
            {
                "id": mid,
                "content": text,
                "author": {"user_openid": user, "member_openid": user},
            },
        )
    meta = PlatformMetadata(name=kind, id=kind, description="test")
    result = CLASSES[kind](text, abm, meta, abm.session_id, SimpleNamespace())
    result.send = AsyncMock()
    return result


@pytest.fixture
async def plugin():
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg.update(wake_prefix=["/"], admins_id=[], plugin_set=["astrbot_plugin_omnikit"])
    metadata = star_map[main.OmniKit.__module__]
    metadata.name, metadata.activated = "astrbot_plugin_omnikit", True
    context = SimpleNamespace(
        get_config=lambda *, umo: cfg,
        get_platform_inst=lambda *args: SimpleNamespace(appid="stable-app"),
    )
    instance = main.OmniKit(context)
    yield instance, cfg
    await instance.terminate()


async def dispatch(plugin, cfg, message):
    waking = WakingCheckStage()
    await waking.initialize(
        SimpleNamespace(
            astrbot_config=cfg,
            db_helper=None,
            astrbot_config_id="test",
            plugin_manager=SimpleNamespace(context=plugin.context),
        )
    )
    await waking.process(message)
    originals = []
    try:
        for handler in message.get_extra("activated_handlers", []):
            if handler.handler_module_path == main.OmniKit.__module__:
                originals.append((handler, handler.handler))
                handler.handler = MethodType(handler.handler, plugin)
        request = StarRequestSubStage()
        await request.initialize(SimpleNamespace(astrbot_config=cfg))
        async for _ in request.process(message):
            pass
    finally:
        for handler, original in originals:
            handler.handler = original


@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("private", [True, False])
async def test_real_commands_and_next_image(plugin, kind, private):
    instance, cfg = plugin
    text = event("/鲸言加密 -- hello  world\n鲸鱼", kind, private=private)
    await dispatch(instance, cfg, text)
    assert text.send.await_count == 1
    cipher = text.send.call_args.args[0].chain[0].text
    assert decode(cipher) == "hello  world\n鲸鱼"
    assert not text.call_llm
    wait = event("/鲸绘解混 3", kind, mid="2", private=private)
    await dispatch(instance, cfg, wait)
    assert "60 秒" in wait.send.call_args.args[0].chain[0].text
    if not private and kind.startswith("qq_official"):
        assert "@机器人" in wait.send.call_args.args[0].chain[0].text
    unrelated = event(
        "",
        kind,
        mid="3",
        images=[Image.fromBytes(png())],
        user="other",
        private=private,
    )
    await dispatch(instance, cfg, unrelated)
    assert not unrelated.send.called
    picture = event("", kind, mid="4", images=[Image.fromBytes(png())], private=private)
    await dispatch(instance, cfg, picture)
    assert picture.send.await_count == 1
    image = picture.send.call_args.args[0].chain[0]
    assert isinstance(image, Image)
    assert (await instance.gateway.api.read(image, 10000)).startswith(b"\x89PNG")
    assert not instance.gateway.pending


@pytest.mark.parametrize("command", ["鲸言", "肥鱼嘀咕", "鲸绘", "鲸绘取消"])
async def test_help_and_cancel(plugin, command):
    instance, cfg = plugin
    message = event("/" + command)
    await dispatch(instance, cfg, message)
    assert message.send.await_count == 1


async def test_prefix_plain_chat_and_disabled_session(plugin):
    instance, cfg = plugin
    plain = event("鲸绘加混")
    await dispatch(instance, cfg, plain)
    assert not plain.send.called and not instance.gateway.pending
    cfg["wake_prefix"] = ["!"]
    message = event("!肥鱼嘀咕 我是肥鱼 你好", mid="2")
    await dispatch(instance, cfg, message)
    assert decode(message.send.call_args.args[0].chain[0].text) == "你好"
    cfg["disabled_plugins"] = ["astrbot_plugin_omnikit"]
    disabled = event("!鲸绘加混", mid="3")
    await dispatch(instance, cfg, disabled)
    assert not disabled.send.called and not instance.gateway.pending


@pytest.mark.parametrize("private", [False, True])
async def test_session_access_uses_current_config(plugin, private):
    instance, cfg = plugin
    message = event("", private=private)
    allowed = instance.gateway.api.allowed
    route = message.unified_msg_origin
    platform = cfg["platform_settings"]
    platform.update(enable_id_white_list=True, id_whitelist=[" ", f" {route} "])
    assert allowed(message)
    platform["id_blacklist"] = [f" {route} " if private else " group "]
    assert not allowed(message)
    platform["id_blacklist"] = []
    platform["id_whitelist"] = ["elsewhere"]
    assert not allowed(message)
    message.role = "admin"
    exemption = "wl_ignore_admin_on_friend" if private else "wl_ignore_admin_on_group"
    platform[exemption] = True
    assert allowed(message)
    platform[exemption] = False
    assert not allowed(message)
    message.platform_meta.name = "webchat"
    assert allowed(message)
    cfg["plugin_set"] = ["*"]
    cfg["disabled_plugins"] = ["astrbot_plugin_omnikit"]
    assert not allowed(message)
    cfg.update(disabled_plugins=[], plugin_set=["another_plugin"])
    assert not allowed(message)


@pytest.mark.parametrize("disable", [False, True])
@pytest.mark.parametrize("processing_error", [False, True])
async def test_image_delivery_with_message_snapshot(
    plugin, monkeypatch, disable, processing_error
):
    instance, cfg = plugin
    picture = event("/鲸绘加混", images=[Image.fromBytes(png())])
    route = picture.unified_msg_origin
    overrides = {}
    storage = Mock()
    storage.get.return_value = {"overrides": overrides}
    router = Mock()
    router.get_conf_id_for_umop.return_value = None
    manager = AstrBotConfigManager(cfg, router, storage)
    manager.abconf_data = {}
    context = instance.context
    context.astrbot_config_mgr = manager
    context.get_config = MethodType(main.Context.get_config, context)
    pipeline = SimpleNamespace(plugin_manager=SimpleNamespace(context=context))
    snapshot, paths = manager._create_message_config(route)
    scope = MessageConfig(route, snapshot, pipeline, paths)

    async def process(*args):
        if disable:
            overrides["disabled_plugins"] = ["astrbot_plugin_omnikit"]
        if processing_error:
            raise TimeoutError
        return png()

    monkeypatch.setattr(instance.gateway, "process", process)
    token = current_message_config.set(scope)
    try:
        await dispatch(instance, cfg, picture)
        assert context.get_config(umo=route) is snapshot
        assert instance.gateway.api.allowed(picture)
    finally:
        current_message_config.reset(token)
    if disable:
        picture.send.assert_not_awaited()
    else:
        picture.send.assert_awaited_once()
        component = picture.send.call_args.args[0].chain[0]
        assert isinstance(component, Plain if processing_error else Image)
    assert instance.gateway.api.allowed(event("鲸绘", mid="2")) == (not disable)


async def test_tts_respects_each_session_on_same_provider(plugin, monkeypatch):
    instance, cfg = plugin
    active, muted = event(""), event("", private=True)
    overrides = {
        muted.unified_msg_origin: {
            **cfg,
            "disabled_plugins": ["astrbot_plugin_omnikit"],
        }
    }
    monkeypatch.setattr(
        instance.context, "get_config", lambda *, umo: overrides.get(umo, cfg)
    )
    source = AsyncMock(spec=TTSProvider)
    source.get_audio.return_value = "upstream.wav"
    monkeypatch.setattr(
        instance.context, "get_provider_by_id", {"source": source}.get, raising=False
    )
    process = AsyncMock(return_value="processed.wav")
    monkeypatch.setattr(instance.tts_binding.service, "process", process)
    provider = main.OmniTTS({"id": "effect", "上游TTS实例ID": "source"}, {})
    try:
        for message, expected in ((muted, "upstream.wav"), (active, "processed.wav")):
            token = current_message_event.set(message)
            try:
                assert await provider.get_audio("hi") == expected
            finally:
                current_message_event.reset(token)
    finally:
        await provider.terminate()
    process.assert_awaited_once()


async def test_official_attachment_normalization():
    raw = PatchedGroupMessage(
        None,
        "event",
        {
            "id": "message",
            "content": "/鲸绘加混 3",
            "group_openid": "group",
            "author": {"member_openid": "user"},
            "attachments": [
                {
                    "content_type": "image/png",
                    "url": "cdn.example/image.png",
                    "filename": "image.png",
                }
            ],
        },
    )
    abm = await QQOfficialPlatformAdapter._parse_from_qqofficial(
        raw, MessageType.GROUP_MESSAGE
    )
    assert abm.message_str.strip() == "/鲸绘加混 3"
    images = [part for part in abm.message if isinstance(part, Image)]
    assert len(images) == 1 and images[0].file == "https://cdn.example/image.png"


async def test_onebot_attachment_normalization():
    platform = AiocqhttpAdapter(
        {"id": "onebot", "ws_reverse_host": "127.0.0.1", "ws_reverse_port": 0},
        {},
        asyncio.Queue(),
    )
    raw = CQEvent(
        {
            "time": 1,
            "self_id": 999,
            "post_type": "message",
            "message_type": "group",
            "sub_type": "normal",
            "message_id": 1,
            "group_id": 123,
            "user_id": 456,
            "sender": {"user_id": 456, "nickname": "Fish", "role": "member"},
            "message": [
                {"type": "text", "data": {"text": "/鲸绘加混 3"}},
                {
                    "type": "image",
                    "data": {
                        "file": "image.png",
                        "url": "https://cdn.example/image.png",
                    },
                },
            ],
            "raw_message": "/鲸绘加混 3",
        }
    )
    abm = await platform.convert_message(raw)
    assert abm.message_str.strip() == "/鲸绘加混 3"
    assert len([p for p in abm.message if isinstance(p, Image)]) == 1


async def test_media_read_local_base64_and_limits(tmp_path):
    adapter = main.Adapter(SimpleNamespace())
    raw = png()
    path = tmp_path / "fish.png"
    path.write_bytes(raw)
    for part in (Image.fromFileSystem(path), Image.fromBytes(raw)):
        assert await adapter.read(part, len(raw)) == raw
        with pytest.raises(ValueError):
            await adapter.read(part, 1)
