# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""On XPU the VeOmni engine must turn a FlashAttention 2 name into VeOmni's Hub FlashAttention 2
when it can be used, and otherwise leave attn_implementation exactly as given."""

import logging
import sys
import types
from dataclasses import dataclass

import pytest

from verl_hardware_plugin.accelerators.xpu.engines import veomni_attn as mod


@dataclass
class _EngineConfig:
    # what verl's VeOmniEngineConfig.__post_init__ turns the default flash_attention_2 into
    attn_implementation: str = "veomni_flash_attention_2_with_sp"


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


def _all_met(monkeypatch, backend="veomni", registered=True, kernels=True):
    monkeypatch.setattr(mod, "modeling_backend", lambda: backend)
    monkeypatch.setattr(mod, "veomni_has_xpu_hub_fa2", lambda: registered)
    monkeypatch.setattr(mod, "kernels_installed", lambda: kernels)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(mod.ENV_SWITCH, raising=False)


@pytest.mark.parametrize("name", sorted(mod.LOCAL_FA2_NAMES))
def test_fa2_names_go_to_the_hub_adapter(monkeypatch, caplog, name):
    _all_met(monkeypatch)
    cfg = _EngineConfig(attn_implementation=name)
    with caplog.at_level(logging.WARNING, logger=mod.__name__):
        mod.remap_engine_attn_implementation(cfg)
    assert cfg.attn_implementation == mod.HUB_FA2
    assert f"{name!r} -> {mod.HUB_FA2!r}" in caplog.text
    assert mod.ENV_SWITCH in caplog.text


@pytest.mark.parametrize(
    ("backend", "registered", "kernels", "reason"),
    [
        ("hf", True, True, "MODELING_BACKEND is 'hf'"),
        ("veomni", False, True, "does not register"),
        ("veomni", True, False, "'kernels' package is not installed"),
    ],
)
def test_fa2_is_kept_with_a_reason_when_the_hub_adapter_cannot_be_used(
    monkeypatch, caplog, backend, registered, kernels, reason
):
    _all_met(monkeypatch, backend=backend, registered=registered, kernels=kernels)
    cfg = _EngineConfig()
    with caplog.at_level(logging.WARNING, logger=mod.__name__):
        mod.remap_engine_attn_implementation(cfg)
    assert cfg.attn_implementation == "veomni_flash_attention_2_with_sp"
    assert reason in caplog.text
    assert "Keeping" in caplog.text


def test_unmet_requirements_lists_every_reason():
    unmet = mod.unmet_requirements(backend="hf", hub_fa2_registered=False, kernels_available=False)
    assert len(unmet) == 3
    assert mod.unmet_requirements(backend="veomni", hub_fa2_registered=True, kernels_available=True) == []


@pytest.mark.parametrize(
    "name",
    ["sdpa", "eager", "veomni_flash_attention_2_hub", "flash_attention_2_hub", "flash_attention_3", "flex_attention"],
)
def test_other_values_are_left_alone_and_silent(monkeypatch, caplog, name):
    monkeypatch.setattr(mod, "veomni_has_xpu_hub_fa2", lambda: pytest.fail("must not probe for a non-FA2 value"))
    cfg = _EngineConfig(attn_implementation=name)
    with caplog.at_level(logging.WARNING, logger=mod.__name__):
        mod.remap_engine_attn_implementation(cfg)
    assert cfg.attn_implementation == name
    assert caplog.text == ""


def test_env_switch_turns_the_remap_off(monkeypatch):
    monkeypatch.setenv(mod.ENV_SWITCH, "0")
    _all_met(monkeypatch)
    cfg = _EngineConfig()
    mod.remap_engine_attn_implementation(cfg)
    assert cfg.attn_implementation == "veomni_flash_attention_2_with_sp"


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


def test_modeling_backend_without_veomni_reads_the_env(monkeypatch):
    monkeypatch.setitem(sys.modules, "veomni.utils.env", None)
    monkeypatch.delenv("MODELING_BACKEND", raising=False)
    assert mod.modeling_backend() == "veomni"
    monkeypatch.setenv("MODELING_BACKEND", "hf")
    assert mod.modeling_backend() == "hf"


def test_module_imports_neither_verl_nor_veomni():
    src = open(mod.__file__).read()
    top_level_imports = [line for line in src.splitlines() if line.startswith(("import ", "from "))]
    assert not any("verl" in line.split()[1] or "veomni" in line.split()[1] for line in top_level_imports)
