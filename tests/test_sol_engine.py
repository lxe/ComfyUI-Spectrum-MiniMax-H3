import pytest
import torch

from comfyui_spectrum_h3.sol_engine import (
    MiniMaxH3SolEngineRuntime,
    SolEngineConfig,
    _OuterSampleScope,
)


def test_sol_engine_config_validates_policy_ranges():
    assert SolEngineConfig().validate().cache_threshold == pytest.approx(0.08)
    with pytest.raises(ValueError, match="tau"):
        SolEngineConfig(tau=0.0).validate()
    with pytest.raises(ValueError, match="dense_steps"):
        SolEngineConfig(dense_steps=-1).validate()
    with pytest.raises(ValueError, match="dense_layers"):
        SolEngineConfig(dense_layers=-1).validate()
    with pytest.raises(ValueError, match="cache_threshold"):
        SolEngineConfig(cache_threshold=-0.01).validate()


def test_outer_sample_scope_preserves_one_sigma_noop_schedule():
    runtime = MiniMaxH3SolEngineRuntime(SolEngineConfig())
    scope = _OuterSampleScope(runtime)
    latent = object()
    calls = []

    def executor(*args, **kwargs):
        calls.append((args, kwargs))
        return latent

    result = scope(
        executor,
        noise=object(),
        latent_image=latent,
        sampler=object(),
        sigmas=torch.tensor([0.9524]),
        latent_shapes={"samples": (1, 2, 3)},
    )

    assert result is latent
    assert len(calls) == 1
    assert calls[0][0][3].tolist() == pytest.approx([0.9524])
    assert calls[0][1]["latent_shapes"] == {"samples": (1, 2, 3)}
    assert runtime.active is False


def test_first_block_cache_replays_tail_residual_when_head_change_is_small():
    runtime = MiniMaxH3SolEngineRuntime(SolEngineConfig(cache_threshold=0.08))
    runtime.begin(20)
    runtime.observe_model_call(sequence_length=8, video_start=2)

    block_input = torch.zeros(8, 4)
    head_output = torch.full((8, 4), 0.5)
    first = runtime.after_head_block(block_input.clone(), head_output.clone())
    final = first.clone().add_(0.25)
    runtime.finish_tail_block(final)

    runtime.observe_model_call(sequence_length=8, video_start=2)
    nearby_head = torch.full((8, 4), 0.51)
    replayed = runtime.after_head_block(block_input.clone(), nearby_head.clone())

    assert runtime.cache_mode == "skip"
    assert runtime.cache_skips == 1
    assert torch.allclose(replayed, nearby_head + 0.25)


def test_first_block_cache_refreshes_when_head_change_exceeds_threshold():
    runtime = MiniMaxH3SolEngineRuntime(SolEngineConfig(cache_threshold=0.08))
    runtime.begin(20)
    runtime.observe_model_call(sequence_length=8, video_start=2)
    block_input = torch.zeros(8, 4)
    first = runtime.after_head_block(block_input.clone(), torch.full((8, 4), 0.5))
    runtime.finish_tail_block(first.clone().add_(0.25))

    runtime.observe_model_call(sequence_length=8, video_start=2)
    runtime.after_head_block(block_input.clone(), torch.full((8, 4), 0.7))

    assert runtime.cache_mode == "run"
    assert runtime.cache_actual == 2
    assert runtime.cache_skips == 0
