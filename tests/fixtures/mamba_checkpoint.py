# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Explicit, reversible activation of the Mamba checkpoint cache adapters."""

from __future__ import annotations

import pytest


@pytest.fixture
def mamba_checkpoint_contract():
    from vllm.v1 import kv_cache_interface as interface
    from vllm.v1.core import single_type_kv_cache_manager as managers
    from vllm.v1.core.sched import scheduler

    from vllm_hcu.patch.platform.framework_opt import (
        patch_mamba_checkpoint_cache,
        patch_mamba_checkpoint_interface,
        patch_mamba_checkpoint_scheduler,
    )

    owners = (
        interface,
        managers,
        scheduler,
        managers.SingleTypeKVCacheManager,
        managers.MambaManager,
        scheduler.Scheduler,
    )
    saved = {owner: dict(vars(owner)) for owner in owners}
    try:
        patch_mamba_checkpoint_interface.apply_to_module(interface)
        patch_mamba_checkpoint_cache.apply_to_module(managers)
        patch_mamba_checkpoint_scheduler.apply_to_module(scheduler)
        yield
    finally:
        for owner, attributes in saved.items():
            for name in set(vars(owner)) - attributes.keys():
                delattr(owner, name)
            for name, value in attributes.items():
                if vars(owner).get(name) is not value:
                    setattr(owner, name, value)
