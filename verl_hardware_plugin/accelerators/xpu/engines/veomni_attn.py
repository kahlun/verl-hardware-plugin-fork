# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Select VeOmni's Hub FlashAttention 2 on Intel XPU when a recipe asks for FlashAttention 2.

verl's VeOmni engine config defaults to ``attn_implementation: flash_attention_2`` and rewrites it
to ``veomni_flash_attention_2_with_sp`` (``VeOmniEngineConfig.__post_init__``). VeOmni serves
``flash_attention_2``, ``veomni_flash_attention_2`` and ``veomni_flash_attention_2_with_sp`` from the
local ``flash_attn`` package, which has no XPU build, so a recipe written for CUDA fails at model
build on XPU.

``veomni_flash_attention_2_hub`` is the same VeOmni FlashAttention 2 adapter (the same
``bind_flash_attention_forward`` wrapper: Ulysses exchange, packed ``cu_seqlens``, mask handling);
only the kernel it calls is loaded from ``kernels-community/flash-attn2`` through the ``kernels``
package. VeOmni registers it for ``xpu`` from ByteDance-Seed/VeOmni#1461 (``1f557cba``) on.

On XPU, a FlashAttention 2 name becomes ``veomni_flash_attention_2_hub`` when all of these hold:

- ``MODELING_BACKEND`` is ``veomni`` (VeOmni's default; Hub names are rejected otherwise);
- the installed VeOmni registers ``veomni_flash_attention_2_hub`` for ``xpu``;
- the ``kernels`` package is installed.

Otherwise, and for every other value, ``attn_implementation`` is left as given and a warning says
why. Set ``VERL_XPU_VEOMNI_ATTN_REMAP=0`` to turn this off.

This module imports neither verl nor VeOmni at load time, so it can be tested without them.
"""

import importlib.util
import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

HUB_FA2 = "veomni_flash_attention_2_hub"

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


def modeling_backend() -> str:
    """VeOmni's ``MODELING_BACKEND`` (``veomni`` unless the user set it)."""
    try:
        from veomni.utils.env import get_env
    except ImportError:
        return os.getenv("MODELING_BACKEND", "veomni")
    return get_env("MODELING_BACKEND")


def unmet_requirements(*, backend: str, hub_fa2_registered: bool, kernels_available: bool) -> list[str]:
    """What stops ``veomni_flash_attention_2_hub`` from being used; empty when it can be."""
    unmet = []
    if backend != "veomni":
        unmet.append(f"MODELING_BACKEND is {backend!r}, and VeOmni accepts Hub attention only with 'veomni'")
    if not hub_fa2_registered:
        unmet.append(
            f"the installed VeOmni does not register {HUB_FA2!r} for xpu "
            "(needs ByteDance-Seed/VeOmni#1461, commit 1f557cba or later)"
        )
    if not kernels_available:
        unmet.append("the 'kernels' package is not installed (pip install kernels)")
    return unmet


def remap_engine_attn_implementation(engine_config) -> None:
    """Rewrite ``engine_config.attn_implementation`` in place for XPU (see the module docstring)."""
    if os.getenv(ENV_SWITCH, "1") == "0":
        return
    requested = engine_config.attn_implementation
    if requested not in LOCAL_FA2_NAMES:
        return

    unmet = unmet_requirements(
        backend=modeling_backend(),
        hub_fa2_registered=veomni_has_xpu_hub_fa2(),
        kernels_available=kernels_installed(),
    )
    if unmet:
        logger.warning(
            f"attn_implementation={requested!r} needs the flash_attn package, which has no XPU build, and "
            f"{HUB_FA2!r} cannot be used instead: {'; '.join(unmet)}. Keeping {requested!r}; model build will "
            "fail unless flash_attn is importable. Fix the above, or set attn_implementation=sdpa."
        )
        return

    logger.warning(
        f"attn_implementation={requested!r} -> {HUB_FA2!r} on XPU: same VeOmni FlashAttention 2 adapter, "
        f"kernel from kernels-community/flash-attn2 (the flash_attn package has no XPU build). "
        f"Set {ENV_SWITCH}=0 to keep the value as given."
    )
    engine_config.attn_implementation = HUB_FA2
