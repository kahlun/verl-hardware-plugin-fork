# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""On XPU the VeOmni engine must turn a FlashAttention 2 request into the Hub adapter when the
installed VeOmni registers it for xpu, into sdpa otherwise, and leave every other value alone."""

import logging
import sys
import types
from dataclasses import dataclass

import pytest

from verl_hardware_plugin.accelerators.xpu.engines import veomni_attn as mod


@dataclass
class _EngineConfig:
    attn_implementation: str = "flash_attention_2"


@dataclass
class _Requirement:
    device: str


@dataclass
class _Entry:
    impl: str
    requirement: object = None


def _install_fake_veomni(monkeypatch, entries):
    registry = types.SimpleNamespace(list_entries=lambda op, variant: list(entries))
    veomni = types.ModuleType("veomni")
    ops = types.ModuleType("veomni.ops")
    reg = types.ModuleType("veomni.ops.registry")
    reg.OP_REGISTRY = registry
    monkeypatch.setitem(sys.modules, "veomni", veomni)
    monkeypatch.setitem(sys.modules, "veomni.ops", ops)
    monkeypatch.setitem(sys.modules, "veomni.ops.registry", reg)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(mod.ENV_SWITCH, raising=False)


@pytest.mark.parametrize("name", sorted(mod.LOCAL_FA2_NAMES))
def test_fa2_names_go_to_the_hub_adapter_when_available(name):
    assert mod.resolve_xpu_attn_implementation(name, hub_fa2_registered=True, kernels_available=True) == mod.HUB_FA2


@pytest.mark.parametrize(("registered", "kernels"), [(False, True), (True, False), (False, False)])
def test_fa2_falls_back_to_sdpa_without_the_hub_adapter(registered, kernels):
    resolved = mod.resolve_xpu_attn_implementation(
        "flash_attention_2", hub_fa2_registered=registered, kernels_available=kernels
    )
    assert resolved == mod.SDPA


@pytest.mark.parametrize(
    "name",
    ["sdpa", "eager", "veomni_flash_attention_2_hub", "flash_attention_2_hub", "flash_attention_3", "flex_attention"],
)
def test_other_values_are_left_alone(name):
    for registered in (True, False):
        assert mod.resolve_xpu_attn_implementation(name, hub_fa2_registered=registered, kernels_available=True) == name


def test_registry_probe_finds_only_an_xpu_row(monkeypatch):
    _install_fake_veomni(monkeypatch, [_Entry(mod.HUB_FA2, _Requirement("cuda")), _Entry("sdpa")])
    assert mod.veomni_has_xpu_hub_fa2() is False  # verl's pinned VeOmni: cuda row only

    _install_fake_veomni(
        monkeypatch, [_Entry(mod.HUB_FA2, _Requirement("cuda")), _Entry(mod.HUB_FA2, _Requirement("xpu"))]
    )
    assert mod.veomni_has_xpu_hub_fa2() is True  # VeOmni with #1461


def test_registry_probe_is_false_without_veomni_or_with_another_api(monkeypatch):
    monkeypatch.setitem(sys.modules, "veomni.ops.registry", None)  # import raises ImportError
    assert mod.veomni_has_xpu_hub_fa2() is False

    _install_fake_veomni(monkeypatch, [])
    sys.modules["veomni.ops.registry"].OP_REGISTRY = types.SimpleNamespace()  # no list_entries
    assert mod.veomni_has_xpu_hub_fa2() is False


@pytest.mark.parametrize(("registered", "expected"), [(True, mod.HUB_FA2), (False, mod.SDPA)])
def test_engine_config_is_rewritten_in_place_with_a_warning(monkeypatch, caplog, registered, expected):
    monkeypatch.setattr(mod, "veomni_has_xpu_hub_fa2", lambda: registered)
    monkeypatch.setattr(mod, "kernels_installed", lambda: True)
    cfg = _EngineConfig()
    with caplog.at_level(logging.WARNING, logger=mod.__name__):
        mod.remap_engine_attn_implementation(cfg)
    assert cfg.attn_implementation == expected
    assert f"'flash_attention_2' -> '{expected}'" in caplog.text
    assert mod.ENV_SWITCH in caplog.text


def test_engine_config_other_value_untouched_and_silent(monkeypatch, caplog):
    monkeypatch.setattr(mod, "veomni_has_xpu_hub_fa2", lambda: pytest.fail("must not probe for a non-FA2 value"))
    cfg = _EngineConfig(attn_implementation="sdpa")
    with caplog.at_level(logging.WARNING, logger=mod.__name__):
        mod.remap_engine_attn_implementation(cfg)
    assert cfg.attn_implementation == "sdpa"
    assert caplog.text == ""


def test_env_switch_turns_the_remap_off(monkeypatch):
    monkeypatch.setenv(mod.ENV_SWITCH, "0")
    monkeypatch.setattr(mod, "veomni_has_xpu_hub_fa2", lambda: True)
    monkeypatch.setattr(mod, "kernels_installed", lambda: True)
    cfg = _EngineConfig()
    mod.remap_engine_attn_implementation(cfg)
    assert cfg.attn_implementation == "flash_attention_2"


def test_module_imports_neither_verl_nor_veomni():
    src = open(mod.__file__).read()
    top_level_imports = [line for line in src.splitlines() if line.startswith(("import ", "from "))]
    assert not any("verl" in line.split()[1] or "veomni" in line.split()[1] for line in top_level_imports)
