from __future__ import annotations

import torch

from comfyui_spectrum_h3.residual_cache import (
    CACHE_RANGES_KEY,
    CACHE_TIMESTEP_KEY,
    MiniMaxH3ResidualCacheRuntime,
    ResidualCacheConfig,
    _BlockReplacement,
)


def _runtime(**overrides):
    values = {
        "reuse_threshold": 0.05,
        "start_percent": 0.0,
        "end_percent": 1.0,
        "max_steps": 2,
        "storage": "auto",
        "verbose": False,
    }
    values.update(overrides)
    runtime = MiniMaxH3ResidualCacheRuntime(ResidualCacheConfig(**values))
    runtime.begin(6)
    return runtime


def _execute_stack(runtime, hidden, timestep, delta=2.0, block_count=3):
    options = {
        CACHE_RANGES_KEY: ((2, hidden.shape[0]),),
        CACHE_TIMESTEP_KEY: timestep,
    }
    output = hidden
    calls = []
    for index in range(block_count):
        replacement = _BlockReplacement(runtime, index, block_count)

        def original(args, *, current=index):
            calls.append(current)
            return {"img": args["img"] + delta}

        output = replacement(
            {"img": output, "transformer_options": options},
            {"original_block": original},
        )["img"]
    return output, calls


def test_reuses_complete_stack_residual_then_forces_refresh():
    runtime = _runtime(reuse_threshold=1.0, max_steps=1)
    hidden = torch.ones(12, 8)

    actual, calls = _execute_stack(runtime, hidden, timestep=1.0)
    assert calls == [0, 1, 2]
    assert torch.equal(actual, hidden + 6.0)

    skipped, calls = _execute_stack(runtime, hidden * 1.001, timestep=0.9)
    assert calls == []
    assert torch.allclose(skipped, hidden * 1.001 + 6.0)

    refreshed, calls = _execute_stack(runtime, hidden * 1.002, timestep=0.8)
    assert calls == [0, 1, 2]
    assert torch.allclose(refreshed, hidden * 1.002 + 6.0)
    assert runtime.run_count == 2
    assert runtime.skip_count == 1


def test_threshold_and_sampling_range_prevent_reuse():
    runtime = _runtime(reuse_threshold=0.0, start_percent=0.5, end_percent=0.75)
    hidden = torch.ones(12, 8)

    for timestep in (1.0, 0.9, 0.8):
        _, calls = _execute_stack(runtime, hidden, timestep=timestep)
        assert calls == [0, 1, 2]
    assert runtime.skip_count == 0


def test_layout_change_discards_cached_residual():
    runtime = _runtime(reuse_threshold=1.0)
    _, _ = _execute_stack(runtime, torch.ones(12, 8), timestep=1.0)
    _, calls = _execute_stack(runtime, torch.ones(14, 8), timestep=0.9)
    assert calls == [0, 1, 2]
    assert runtime.run_count == 1
    assert runtime.skip_count == 0


def test_cpu_storage_and_finish_clear_tensors():
    runtime = _runtime(storage="cpu")
    _, _ = _execute_stack(runtime, torch.ones(12, 8), timestep=1.0)
    assert runtime.cached_residual is not None
    assert runtime.cached_residual.device.type == "cpu"
    runtime.finish()
    assert not runtime.active
    assert runtime.cached_residual is None
