from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import torch

from .minimax_h3 import _resolve_layout, is_native_minimax_h3, target_segments

LOG = logging.getLogger(__name__)

CACHE_RANGES_KEY = "spectrum_h3_cache_ranges"
CACHE_TIMESTEP_KEY = "spectrum_h3_cache_timestep"
CACHE_WRAPPER_KEY = "spectrum_minimax_h3_residual_cache"


@dataclass(frozen=True, slots=True)
class ResidualCacheConfig:
    reuse_threshold: float = 0.05
    start_percent: float = 0.15
    end_percent: float = 0.90
    max_steps: int = 2
    storage: str = "auto"
    verbose: bool = False

    def validate(self) -> "ResidualCacheConfig":
        if not 0.0 <= self.reuse_threshold <= 1.0:
            raise ValueError("reuse_threshold must be between 0 and 1")
        if not 0.0 <= self.start_percent <= 1.0:
            raise ValueError("start_percent must be between 0 and 1")
        if not 0.0 <= self.end_percent <= 1.0:
            raise ValueError("end_percent must be between 0 and 1")
        if self.start_percent > self.end_percent:
            raise ValueError("start_percent must be less than or equal to end_percent")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError("max_steps must be an integer of at least 1")
        if self.storage not in {"auto", "cpu"}:
            raise ValueError("storage must be 'auto' or 'cpu'")
        return self


class MiniMaxH3ResidualCacheRuntime:
    """Approximate full-transformer residual reuse scoped to one sampling run."""

    def __init__(self, config: ResidualCacheConfig):
        self.config = config.validate()
        self.total_steps = 1
        self.active = False
        self._started_at = 0.0
        self.reset()

    def reset(self) -> None:
        self.cached_residual: torch.Tensor | None = None
        self.previous_feature_signature: torch.Tensor | None = None
        self.layout_signature: tuple[Any, ...] | None = None
        self.last_seen_timestep: float | None = None
        self.step_counter = 0
        self.accumulated_relative_l1 = 0.0
        self.consecutive_skips = 0
        self.run_count = 0
        self.skip_count = 0
        self._mode: str | None = None
        self._pending_start: torch.Tensor | None = None

    def begin(self, total_steps: int) -> None:
        self.reset()
        self.total_steps = max(1, int(total_steps))
        self.active = True
        self._started_at = time.perf_counter()
        if self.config.verbose:
            LOG.warning(
                "Spectrum H3 residual cache start steps=%s threshold=%.4f range=%.0f%%-%.0f%% max_skips=%s storage=%s",
                self.total_steps,
                self.config.reuse_threshold,
                self.config.start_percent * 100.0,
                self.config.end_percent * 100.0,
                self.config.max_steps,
                self.config.storage,
            )

    def finish(self) -> None:
        elapsed = time.perf_counter() - self._started_at if self._started_at else 0.0
        total = self.run_count + self.skip_count
        if self.config.verbose and total:
            theoretical = total / max(1, self.run_count)
            LOG.warning(
                "Spectrum H3 residual cache summary skipped=%s/%s actual=%s theoretical_block_stack_speedup=%.2fx elapsed=%.2fs",
                self.skip_count,
                total,
                self.run_count,
                theoretical,
                elapsed,
            )
        self.active = False
        self.reset()

    @staticmethod
    def _feature_signature(
        hidden_states: torch.Tensor,
        cache_ranges: tuple[tuple[int, int], ...],
    ) -> torch.Tensor:
        max_dim = min(64, int(hidden_states.shape[-1]))
        signatures = []
        for start, end in cache_ranges:
            start = max(0, int(start))
            end = min(int(end), int(hidden_states.shape[0]))
            length = end - start
            if length <= 0:
                continue
            stride = max(1, length // 100)
            sampled = hidden_states[start:end:stride, :max_dim]
            signatures.append(sampled.detach().abs().mean(dim=-1))
        if not signatures:
            stride = max(1, int(hidden_states.shape[0]) // 200)
            sampled = hidden_states[::stride, :max_dim]
            return sampled.detach().abs().mean(dim=-1).clone()
        return torch.cat(signatures).clone()

    @staticmethod
    def _timestep_value(value: Any) -> float | None:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            return float(value.detach().flatten()[0].item())
        if isinstance(value, (int, float)):
            return float(value)
        return None

    def _store_residual(self, residual: torch.Tensor) -> None:
        try:
            if self.config.storage == "cpu":
                self.cached_residual = residual.detach().to("cpu", copy=True)
            else:
                self.cached_residual = residual.detach().clone()
        except torch.OutOfMemoryError:
            if self.config.storage == "cpu":
                raise
            LOG.warning("Spectrum H3 residual cache VRAM allocation failed; falling back to CPU storage")
            self.cached_residual = residual.detach().to("cpu", copy=True)

    def _apply_residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = self.cached_residual
        if residual is None:
            return hidden_states
        if residual.device != hidden_states.device or residual.dtype != hidden_states.dtype:
            residual = residual.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True)
        return hidden_states + residual

    def begin_block_stack(
        self,
        hidden_states: torch.Tensor,
        timestep: Any,
        cache_ranges: tuple[tuple[int, int], ...],
        block_count: int,
    ) -> str:
        if not self.active:
            self._mode = "passthrough"
            return self._mode

        current_layout = (
            tuple(int(value) for value in hidden_states.shape),
            hidden_states.dtype,
            hidden_states.device,
            int(block_count),
            cache_ranges,
        )
        if self.layout_signature is None:
            self.layout_signature = current_layout
        elif self.layout_signature != current_layout:
            total_steps = self.total_steps
            self.reset()
            self.total_steps = total_steps
            self.layout_signature = current_layout

        timestep_value = self._timestep_value(timestep)
        if timestep_value is None:
            self._mode = "passthrough"
            return self._mode
        if self.last_seen_timestep != timestep_value:
            self.last_seen_timestep = timestep_value
            self.step_counter += 1

        progress = self.step_counter / max(1, self.total_steps)
        in_cache_range = self.config.start_percent <= progress <= self.config.end_percent
        reason = "initial step"
        if self.cached_residual is not None and self.previous_feature_signature is not None:
            current_signature = self._feature_signature(hidden_states, cache_ranges)
            current_float = current_signature.float()
            previous_float = self.previous_feature_signature.float()
            if current_float.shape != previous_float.shape:
                self.cached_residual = None
                self.previous_feature_signature = None
                reason = "feature signature changed"
            else:
                difference = (current_float - previous_float).abs().mean().item()
                denominator = previous_float.abs().mean().item() + 1e-6
                self.accumulated_relative_l1 += difference / denominator
                below_threshold = self.accumulated_relative_l1 < self.config.reuse_threshold
                below_skip_limit = self.consecutive_skips < self.config.max_steps
                if below_threshold and below_skip_limit and in_cache_range:
                    self.skip_count += 1
                    self.consecutive_skips += 1
                    self._mode = "skip"
                    if self.config.verbose:
                        LOG.warning(
                            "Spectrum H3 residual cache step=%s SKIP relative_l1=%.4f threshold=%.4f",
                            self.step_counter,
                            self.accumulated_relative_l1,
                            self.config.reuse_threshold,
                        )
                    return self._mode
                reasons = []
                if not below_threshold:
                    reasons.append("threshold reached")
                if not below_skip_limit:
                    reasons.append("maximum consecutive skips reached")
                if not in_cache_range:
                    reasons.append("outside cache range")
                reason = ", ".join(reasons) or "cache refresh"

        if self.config.verbose:
            LOG.warning("Spectrum H3 residual cache step=%s RUN reason=%s", self.step_counter, reason)
        self.run_count += 1
        self.consecutive_skips = 0
        self.cached_residual = None
        self.previous_feature_signature = self._feature_signature(hidden_states, cache_ranges)
        self._pending_start = hidden_states.detach().clone()
        self._mode = "run"
        return self._mode

    def finish_block_stack(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._mode == "skip":
            output = self._apply_residual(hidden_states)
        elif self._mode == "run":
            if self._pending_start is None or self._pending_start.shape != hidden_states.shape:
                raise RuntimeError("MiniMax H3 residual cache lost its block-stack input")
            self._store_residual(hidden_states - self._pending_start)
            self.accumulated_relative_l1 = 0.0
            output = hidden_states
        else:
            output = hidden_states
        self._pending_start = None
        self._mode = None
        return output


class _BlockReplacement:
    def __init__(
        self,
        runtime: MiniMaxH3ResidualCacheRuntime,
        index: int,
        block_count: int,
        previous_replacement: Any = None,
    ) -> None:
        self.runtime = runtime
        self.index = int(index)
        self.block_count = int(block_count)
        self.previous_replacement = previous_replacement

    def _run_original(self, args: dict[str, Any], extra_options: dict[str, Any]) -> dict[str, Any]:
        if self.previous_replacement is not None:
            return self.previous_replacement(args, extra_options)
        return extra_options["original_block"](args)

    def __call__(self, args: dict[str, Any], extra_options: dict[str, Any]) -> dict[str, Any]:
        options = args.get("transformer_options") or {}
        cache_ranges = tuple(tuple(pair) for pair in options.get(CACHE_RANGES_KEY, ()))
        timestep = options.get(CACHE_TIMESTEP_KEY)
        if self.index == 0:
            mode = self.runtime.begin_block_stack(args["img"], timestep, cache_ranges, self.block_count)
        else:
            mode = self.runtime._mode

        if mode in {"run", "passthrough", None}:
            result = self._run_original(args, extra_options)
        else:
            result = {"img": args["img"]}

        if self.index == self.block_count - 1 and mode in {"run", "skip"}:
            result = dict(result)
            result["img"] = self.runtime.finish_block_stack(result["img"])
        return result


class _OuterSampleScope:
    def __init__(self, runtime: MiniMaxH3ResidualCacheRuntime) -> None:
        self.runtime = runtime

    def __call__(
        self,
        executor,
        noise,
        latent_image,
        sampler,
        sigmas,
        denoise_mask=None,
        callback=None,
        disable_pbar=False,
        seed=None,
        latent_shapes=None,
    ):
        if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or len(sigmas) < 2:
            raise ValueError("MiniMax H3 residual cache could not read the sampler sigma schedule")
        self.runtime.begin(len(sigmas) - 1)
        try:
            return executor(
                noise,
                latent_image,
                sampler,
                sigmas,
                denoise_mask,
                callback,
                disable_pbar,
                seed,
                latent_shapes=latent_shapes,
            )
        finally:
            self.runtime.finish()


class _DiffusionModelScope:
    def __init__(self, runtime: MiniMaxH3ResidualCacheRuntime) -> None:
        self.runtime = runtime

    def __call__(
        self,
        executor,
        x,
        timestep,
        context,
        transformer_options=None,
        minimax_payload=None,
        **kwargs,
    ):
        options = transformer_options or {}
        inner = executor.class_obj
        if not self.runtime.active or not is_native_minimax_h3(inner):
            return executor(
                x,
                timestep,
                context,
                options,
                minimax_payload=minimax_payload,
                **kwargs,
            )
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            return executor(x, timestep, context, options, minimax_payload=minimax_payload, **kwargs)

        video_x, audio_x = x
        payload = minimax_payload or {}
        layout = _resolve_layout(inner, context, video_x, audio_x, payload)
        audio_range, video_range = target_segments(layout)
        local_options = dict(options)
        local_options[CACHE_RANGES_KEY] = (audio_range, video_range)
        local_options[CACHE_TIMESTEP_KEY] = timestep
        return executor(
            x,
            timestep,
            context,
            local_options,
            minimax_payload=minimax_payload,
            **kwargs,
        )


def install_residual_cache(model: Any, runtime: MiniMaxH3ResidualCacheRuntime) -> None:
    import comfy.patcher_extension

    inner = model.model.diffusion_model
    block_count = len(inner.blocks)
    if block_count < 1:
        raise RuntimeError("native MiniMax H3 has no transformer blocks to cache")

    wrapper_types = comfy.patcher_extension.WrappersMP
    model.add_wrapper_with_key(wrapper_types.OUTER_SAMPLE, CACHE_WRAPPER_KEY, _OuterSampleScope(runtime))
    model.add_wrapper_with_key(wrapper_types.DIFFUSION_MODEL, CACHE_WRAPPER_KEY, _DiffusionModelScope(runtime))

    transformer_options = model.model_options.setdefault("transformer_options", {})
    replacements = transformer_options.get("patches_replace", {}).get("dit", {})
    for index in range(block_count):
        previous = replacements.get(("double_block", index))
        model.set_model_patch_replace(
            _BlockReplacement(runtime, index, block_count, previous),
            "dit",
            "double_block",
            index,
        )


__all__ = [
    "MiniMaxH3ResidualCacheRuntime",
    "ResidualCacheConfig",
    "install_residual_cache",
]
