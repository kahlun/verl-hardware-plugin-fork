# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Pick an attention backend that works on Intel XPU for the VeOmni engine.

verl's VeOmni engine config defaults to ``attn_implementation: flash_attention_2``, and recipes
written for CUDA keep that value. In VeOmni, ``flash_attention_2`` (and ``veomni_flash_attention_2``)
needs the local ``flash_attn`` package, which has no XPU build, so the recipe fails at model build
on XPU. VeOmni's Hub FlashAttention 2 adapter, ``veomni_flash_attention_2_hub``, loads the
``kernels-community/flash-attn2`` kernel instead, and VeOmni registers it for ``xpu`` from
ByteDance-Seed/VeOmni#1461 on.

So on XPU, a FlashAttention 2 request becomes ``veomni_flash_attention_2_hub`` when the installed
VeOmni registers that adapter for ``xpu`` and the ``kernels`` package is installed, and ``sdpa``
otherwise. Any other value is left alone. Set ``VERL_XPU_VEOMNI_ATTN_REMAP=0`` to turn this off.

This module imports neither verl nor VeOmni at load time, so it can be tested without them.
"""

import importlib.util
import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

HUB_FA2 = "veomni_flash_attention_2_hub"
SDPA = "sdpa"

# Names that select FlashAttention 2 through the local flash_attn package.
LOCAL_FA2_NAMES = frozenset({"flash_attention_2", "veomni_flash_attention_2", "veomni_flash_attention_2_with_sp"})

ENV_SWITCH = "VERL_XPU_VEOMNI_ATTN_REMAP"


def veomni_has_xpu_hub_fa2() -> bool:
    """Whether the installed VeOmni registers the Hub FlashAttention 2 adapter for ``xpu``."""
    try:
        from veomni.ops.registry import OP_REGISTRY
    except ImportError:
        return False
    try:
        entries = OP_REGISTRY.list_entries("attention", "standard")
    except Exception:  # registry API differs from the one this check was written against
        return False
    return any(
        getattr(entry, "impl", None) == HUB_FA2
        and getattr(getattr(entry, "requirement", None), "device", None) == "xpu"
        for entry in entries
    )


def kernels_installed() -> bool:
    """Whether the Hugging Face ``kernels`` package, which loads the Hub kernel, is installed."""
    return importlib.util.find_spec("kernels") is not None


def resolve_xpu_attn_implementation(
    attn_implementation: str, *, hub_fa2_registered: bool, kernels_available: bool
) -> str:
    """Return the attention backend to use on XPU for a requested ``attn_implementation``."""
    if attn_implementation not in LOCAL_FA2_NAMES:
        return attn_implementation
    if hub_fa2_registered and kernels_available:
        return HUB_FA2
    return SDPA


def remap_engine_attn_implementation(engine_config) -> None:
    """Rewrite ``engine_config.attn_implementation`` in place for XPU (see the module docstring)."""
    if os.getenv(ENV_SWITCH, "1") == "0":
        return
    requested = engine_config.attn_implementation
    if requested not in LOCAL_FA2_NAMES:
        return

    hub_fa2_registered = veomni_has_xpu_hub_fa2()
    kernels_available = kernels_installed()
    resolved = resolve_xpu_attn_implementation(
        requested, hub_fa2_registered=hub_fa2_registered, kernels_available=kernels_available
    )

    if resolved == HUB_FA2:
        why = "the flash_attn package has no XPU build"
    elif not hub_fa2_registered:
        why = (
            f"the flash_attn package has no XPU build, and the installed VeOmni does not register {HUB_FA2!r} "
            "for xpu (that needs ByteDance-Seed/VeOmni#1461, commit 1f557cba or later)"
        )
    else:
        why = f"the flash_attn package has no XPU build, and {HUB_FA2!r} needs the 'kernels' package"
    logger.warning(
        f"attn_implementation={requested!r} -> {resolved!r} on XPU: {why}. "
        f"Set {ENV_SWITCH}=0 to keep the value as given."
    )
    engine_config.attn_implementation = resolved
