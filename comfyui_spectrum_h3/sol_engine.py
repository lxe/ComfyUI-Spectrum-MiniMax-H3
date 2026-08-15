from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .minimax_h3 import _resolve_layout, is_native_minimax_h3, target_segments


LOG = logging.getLogger(__name__)

SOL_LAYER_KEY = "spectrum_h3_sol_layer"
SOL_RUNTIME_KEY = "spectrum_h3_sol_runtime"
SOL_WRAPPER_KEY = "spectrum_minimax_h3_sol_engine"


@dataclass(frozen=True, slots=True)
class SolEngineConfig:
    tau: float = 1.0
    dense_steps: int = 10
    dense_layers: int = 2
    first_block_cache: bool = True
    cache_threshold: float = 0.08
    strict: bool = True
    verbose: bool = False

    def validate(self) -> "SolEngineConfig":
        if self.tau <= 0.0:
            raise ValueError("tau must be greater than zero")
        if self.dense_steps < 0:
            raise ValueError("dense_steps must be non-negative")
        if self.dense_layers < 0:
            raise ValueError("dense_layers must be non-negative")
        if self.cache_threshold < 0.0:
            raise ValueError("cache_threshold must be non-negative")
        return self


class MiniMaxH3SolEngineRuntime:
    """Request-scoped Sol-Attn policy plus a Comfy-native FirstBlockCache port."""

    def __init__(self, config: SolEngineConfig):
        self.config = config.validate()
        self.active = False
        self.total_steps = 0
        self.started_at = 0.0
        self.reset()

    def reset(self) -> None:
        self.step = -1
        self.layer = -1
        self.video_start = 0
        self.sequence_length = 0
        self.sparse_calls = 0
        self.dense_calls = 0
        self.declined: dict[str, int] = {}
        self.cache_actual = 0
        self.cache_skips = 0
        self.cache_mode = "run"
        self.head_block_residual: torch.Tensor | None = None
        self.head_block_output: torch.Tensor | None = None
        self.tail_block_residual: torch.Tensor | None = None

    def begin(self, total_steps: int) -> None:
        self.reset()
        self.total_steps = max(1, int(total_steps))
        self.started_at = time.perf_counter()
        self.active = True

    def finish(self) -> None:
        elapsed = time.perf_counter() - self.started_at if self.started_at else 0.0
        total_cache = self.cache_actual + self.cache_skips
        LOG.warning(
            "MiniMax H3 Sol-Engine summary sparse_calls=%s dense_calls=%s "
            "fbc_skips=%s/%s elapsed=%.2fs declines=%s",
            self.sparse_calls,
            self.dense_calls,
            self.cache_skips,
            total_cache,
            elapsed,
            self.declined,
        )
        self.active = False
        # Release the two full-sequence cache tensors without changing the stats
        # already emitted above.
        self.head_block_residual = None
        self.head_block_output = None
        self.tail_block_residual = None

    def observe_model_call(self, sequence_length: int, video_start: int) -> None:
        self.step += 1
        self.layer = -1
        self.sequence_length = int(sequence_length)
        self.video_start = int(video_start)

    def decline(self, reason: str) -> None:
        self.declined[reason] = self.declined.get(reason, 0) + 1

    def should_use_sparse(self, q: torch.Tensor, heads: int, options: dict[str, Any]) -> bool:
        layer = options.get(SOL_LAYER_KEY)
        if not self.active:
            self.decline("inactive")
            return False
        if layer is None:
            self.decline("not_dit_block")
            return False
        self.layer = int(layer)
        if self.step < self.config.dense_steps:
            self.decline("warmup_step")
            return False
        if self.layer < self.config.dense_layers:
            self.decline("warmup_layer")
            return False
        if (
            q.ndim != 4
            or q.shape[0] != 1
            or int(q.shape[1]) != int(heads)
            or int(q.shape[-1]) != 128
            or int(q.shape[-2]) != self.sequence_length
            or q.dtype != torch.bfloat16
            or q.device.type != "cuda"
        ):
            self.decline("ineligible_tensor")
            return False
        return True

    @torch.compiler.disable
    def after_head_block(self, original: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Apply Diffusers FirstBlockCache semantics after the always-fresh first block.

        Native Comfy H3 updates the hidden stream in place, unlike Diffusers H3,
        so ``original`` is an explicit clone taken immediately before block zero.
        It is recycled in place into the new first-block residual to keep peak
        memory bounded.
        """
        original.neg_().add_(output)
        current_residual = original
        should_compute = self.head_block_residual is None or self.tail_block_residual is None
        relative_l1 = None
        if not should_compute:
            previous = self.head_block_residual
            assert previous is not None
            numerator = (current_residual - previous).abs().mean()
            denominator = previous.abs().mean().clamp(min=1e-8)
            relative_l1 = float((numerator / denominator).item())
            should_compute = relative_l1 > self.config.cache_threshold

        if not should_compute:
            self.cache_mode = "skip"
            self.cache_skips += 1
            assert self.tail_block_residual is not None
            output.add_(self.tail_block_residual)
            if self.config.verbose:
                LOG.warning(
                    "MiniMax H3 FirstBlockCache step=%s SKIP relative_l1=%.5f threshold=%.5f",
                    self.step,
                    relative_l1,
                    self.config.cache_threshold,
                )
            return output

        self.cache_mode = "run"
        self.cache_actual += 1
        # The comparison is complete, so retire the old cached pair before
        # allocating the fresh block-zero snapshot.
        self.head_block_residual = current_residual
        self.tail_block_residual = None
        self.head_block_output = output.detach().clone()
        if self.config.verbose:
            LOG.warning(
                "MiniMax H3 FirstBlockCache step=%s RUN relative_l1=%s threshold=%.5f",
                self.step,
                "initial" if relative_l1 is None else f"{relative_l1:.5f}",
                self.config.cache_threshold,
            )
        return output

    def finish_tail_block(self, output: torch.Tensor) -> torch.Tensor:
        if self.cache_mode != "run":
            return output
        head = self.head_block_output
        if head is None or head.shape != output.shape:
            raise RuntimeError("MiniMax H3 FirstBlockCache lost the first-block output")
        head.neg_().add_(output)
        self.tail_block_residual = head
        self.head_block_output = None
        return output


def _dense_fallback(existing, func, *args, **kwargs):
    if existing is not None:
        return existing(func, *args, **kwargs)
    return func(*args, **kwargs)


def _make_attention_override(runtime: MiniMaxH3SolEngineRuntime, existing=None):
    def override(func, q, k, v, heads, *args, **kwargs):
        options = kwargs.get("transformer_options") or {}
        if not runtime.should_use_sparse(q, heads, options):
            runtime.dense_calls += 1
            return _dense_fallback(existing, func, q, k, v, heads, *args, **kwargs)

        try:
            from sol_attn import sol_attn

            qb = q.permute(0, 2, 1, 3).contiguous()
            kb = k.permute(0, 2, 1, 3).contiguous()
            vb = v.permute(0, 2, 1, 3).contiguous()
            prefix = max(0, min(runtime.video_start, int(qb.shape[1])))
            out = sol_attn(
                qb,
                kb,
                vb,
                tau=runtime.config.tau,
                thresh_type="diag",
                kv_splits=1,
                sink_start=0,
                sink_tokens=prefix,
            )
            if prefix:
                scale = kwargs.get("scale")
                dense_prefix = F.scaled_dot_product_attention(
                    q[:, :, :prefix, :],
                    k,
                    v,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=scale,
                )
                out[:, :prefix] = dense_prefix.permute(0, 2, 1, 3)
            runtime.sparse_calls += 1
            return out.reshape(out.shape[0], out.shape[1], -1)
        except Exception:
            if runtime.config.strict:
                raise
            runtime.decline("kernel_error")
            runtime.dense_calls += 1
            LOG.exception("Sol-Attn failed; falling back to the configured dense attention")
            return _dense_fallback(existing, func, q, k, v, heads, *args, **kwargs)

    return override


class _OuterSampleScope:
    def __init__(self, runtime: MiniMaxH3SolEngineRuntime) -> None:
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
        if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or len(sigmas) < 1:
            raise ValueError("MiniMax H3 Sol-Engine could not read the sampler sigma schedule")
        # ComfyUI permits a one-value sigma schedule as an intentional zero-step
        # pass-through.  There are no model calls for Sol-Attn or FirstBlockCache
        # to manage, so preserve the native sampler behavior without opening a
        # runtime scope.
        if len(sigmas) == 1:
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
    def __init__(self, runtime: MiniMaxH3SolEngineRuntime) -> None:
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
            return executor(x, timestep, context, options, minimax_payload=minimax_payload, **kwargs)
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            return executor(x, timestep, context, options, minimax_payload=minimax_payload, **kwargs)

        video_x, audio_x = x
        payload = minimax_payload or {}
        layout = _resolve_layout(inner, context, video_x, audio_x, payload)
        _, video_range = target_segments(layout)
        self.runtime.observe_model_call(int(layout.seq_len), int(video_range[0]))
        local_options = dict(options)
        existing = local_options.get("optimized_attention_override")
        local_options[SOL_RUNTIME_KEY] = self.runtime
        local_options["optimized_attention_override"] = _make_attention_override(self.runtime, existing)
        return executor(
            x,
            timestep,
            context,
            local_options,
            minimax_payload=minimax_payload,
            **kwargs,
        )


class _BlockReplacement:
    def __init__(
        self,
        runtime: MiniMaxH3SolEngineRuntime,
        index: int,
        block_count: int,
        previous_replacement: Any = None,
    ) -> None:
        self.runtime = runtime
        self.index = int(index)
        self.block_count = int(block_count)
        self.previous_replacement = previous_replacement

    def _run_original(self, args: dict[str, Any], extra_options: dict[str, Any]) -> dict[str, Any]:
        local_args = dict(args)
        local_options = dict(local_args.get("transformer_options") or {})
        local_options[SOL_LAYER_KEY] = self.index
        local_args["transformer_options"] = local_options
        if self.previous_replacement is not None:
            return self.previous_replacement(local_args, extra_options)
        return extra_options["original_block"](local_args)

    def __call__(self, args: dict[str, Any], extra_options: dict[str, Any]) -> dict[str, Any]:
        use_fbc = self.runtime.active and self.runtime.config.first_block_cache
        if self.index == 0 and use_fbc:
            original = args["img"].detach().clone()
            result = self._run_original(args, extra_options)
            result = dict(result)
            result["img"] = self.runtime.after_head_block(original, result["img"])
            return result

        if use_fbc and self.runtime.cache_mode == "skip":
            return {"img": args["img"]}

        result = self._run_original(args, extra_options)
        if use_fbc and self.index == self.block_count - 1:
            result = dict(result)
            result["img"] = self.runtime.finish_tail_block(result["img"])
        return result


def install_sol_engine(model: Any, runtime: MiniMaxH3SolEngineRuntime) -> None:
    import comfy.patcher_extension

    inner = model.model.diffusion_model
    block_count = len(inner.blocks)
    if block_count < 3:
        raise RuntimeError("native MiniMax H3 does not expose a usable transformer block stack")

    wrapper_types = comfy.patcher_extension.WrappersMP
    model.add_wrapper_with_key(wrapper_types.OUTER_SAMPLE, SOL_WRAPPER_KEY, _OuterSampleScope(runtime))
    model.add_wrapper_with_key(wrapper_types.DIFFUSION_MODEL, SOL_WRAPPER_KEY, _DiffusionModelScope(runtime))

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
    "MiniMaxH3SolEngineRuntime",
    "SolEngineConfig",
    "install_sol_engine",
]
