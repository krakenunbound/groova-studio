"""Hardware & runtime auto-optimizer for Groova Studio.

Detects the fastest available inference path on any machine (Windows, Linux,
WSL2) without requiring changes to upstream inclusionAI/GroovaMusic files:

  1. sglang     — paged KV cache + FA2 + decode CUDA graphs (Linux + FA2)
  2. compile    — torch.compile(mode="reduce-overhead") on FlowHead (Triton)
  3. cudagraph  — pure PyTorch torch.cuda.CUDAGraph() on FlowHead (Windows/Linux,
                  zero extra dependencies) + cached history_mask + preallocated
                  CFG scratch buffers
  4. eager      — universal PyTorch SDPA fallback

Override anytime with: GROOVA_ACCEL=auto|sglang|compile|cudagraph|eager
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any

import torch
import torch.nn as nn


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _has_fa2() -> bool:
    try:
        from groova.model.qwen import _has_flash_attn_2

        return bool(_has_flash_attn_2())
    except Exception:
        return False


def _is_compiled(mod: nn.Module) -> bool:
    return hasattr(mod, "_orig_mod") or type(mod).__name__ == "OptimizedModule"


def detect_capabilities() -> dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    cc = torch.cuda.get_device_capability(0) if cuda_ok else (0, 0)
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    has_sglang = _has_module("sglang")
    has_triton = _has_module("triton")
    has_fa2 = _has_fa2() if cuda_ok else False
    ampere_plus = cuda_ok and cc[0] >= 8
    override = os.environ.get("GROOVA_ACCEL", "auto").strip().lower()

    if override in ("sglang", "compile", "cudagraph", "eager"):
        preferred = override
    elif cuda_ok and has_sglang and has_fa2 and sys.platform != "win32":
        preferred = "sglang"
    elif cuda_ok and has_triton and (sys.platform != "win32" or os.environ.get("GROOVA_TORCH_COMPILE") == "1"):
        preferred = "compile"
    elif cuda_ok:
        preferred = "cudagraph"
    else:
        preferred = "eager"

    return {
        "override": override,
        "platform": sys.platform,
        "cuda": cuda_ok,
        "gpu_name": gpu_name,
        "compute_capability": f"{cc[0]}.{cc[1]}" if cuda_ok else "n/a",
        "ampere_plus": ampere_plus,
        "torch_version": torch.__version__,
        "flash_attn_2": has_fa2,
        "attn_backend": "flash_attention_2" if has_fa2 else "sdpa",
        "sglang": has_sglang,
        "triton": has_triton,
        "preferred_tier": preferred,
    }


def choose_groova_backend(caps: dict[str, Any]) -> str:
    """Return the backend argument to pass to GroovaMusic(model_dir, backend=...)."""
    if caps["preferred_tier"] == "sglang" and caps["sglang"] and caps["flash_attn_2"]:
        return "sglang"
    return "native"


def enable_gpu_fast_math(caps: dict[str, Any]) -> bool:
    """Enable TF32 on Ampere+ GPUs and cuDNN autotune for MSVAE decoding."""
    if not caps.get("cuda"):
        return False
    enabled_tf32 = False
    try:
        if caps.get("ampere_plus"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            enabled_tf32 = True
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    return enabled_tf32


def install_history_mask_cache(flow_head: nn.Module) -> bool:
    """Cache the static boolean history_mask inside MiniCPMModel.forward.

    Avoids rebuilding the same (L, L) CUDA bool tensor on every Euler step
    (~45,000 allocations per 3-minute song).
    """
    decoder = getattr(flow_head, "decoder", None)
    if decoder is None or not hasattr(decoder, "config"):
        return False
    if getattr(decoder, "_groova_mask_cached", False):
        return True

    orig_forward = decoder.forward
    mask_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}

    def cached_forward(inputs_embeds: torch.Tensor, cond_key_range=None) -> torch.Tensor:
        cfg = decoder.config
        if cond_key_range is None or not cfg.cond_free_layers:
            return orig_forward(inputs_embeds, cond_key_range=cond_key_range)

        start, end = cond_key_range
        length = inputs_embeds.size(1)
        if not 0 <= start <= end <= length:
            raise ValueError("Invalid history token range")

        key = (length, start, end, str(inputs_embeds.device))
        history_mask = mask_cache.get(key)
        if history_mask is None:
            history_mask = torch.ones((length, length), dtype=torch.bool, device=inputs_embeds.device)
            history_mask[:start, start:end] = False
            history_mask[end:, start:end] = False
            mask_cache[key] = history_mask

        position_emb = decoder.rope_emb(length)
        hidden_states = inputs_embeds
        for layer_index, decoder_layer in enumerate(decoder.layers):
            layer_mask = history_mask if layer_index < cfg.cond_free_layers else None
            hidden_states = decoder_layer(
                hidden_states,
                position_emb,
                False,
                attention_mask=layer_mask,
            )
        return decoder.norm(hidden_states)

    decoder.forward = cached_forward
    decoder._groova_mask_cached = True
    return True


class CUDAGraphFlowHead(nn.Module):
    """Captures the fixed-shape FlowHead DiT pass into a native CUDA Graph.

    Works on Windows and Linux with zero Triton/SGLang dependency. Falls back
    automatically to eager execution if capture or parity verification fails.
    """

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self._graphs: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._failed = False
        self._capture_error: str | None = None
        self.replays = 0

    def _sig(self, x, mu, t, cond, dt) -> tuple[Any, ...]:
        return (
            tuple(x.shape),
            x.dtype,
            tuple(mu.shape),
            mu.dtype,
            tuple(t.shape),
            t.dtype,
            tuple(cond.shape),
            cond.dtype,
            tuple(dt.shape),
            dt.dtype,
            str(x.device),
        )

    @torch.inference_mode()
    def _capture(self, x, mu, t, cond, dt, sig: tuple[Any, ...]) -> dict[str, Any] | None:
        try:
            # Static device buffers reused on every replay
            sx = x.contiguous().clone()
            smu = mu.contiguous().clone()
            st = t.contiguous().clone()
            scond = cond.contiguous().clone()
            sdt = dt.contiguous().clone()

            # Compute eager reference for numerical parity verification
            ref_out = self.inner(sx, smu, st, scond, sdt).clone()

            # Warm up on a dedicated side stream before graph capture
            capture_stream = torch.cuda.Stream(device=x.device)
            current_stream = torch.cuda.current_stream(device=x.device)
            capture_stream.wait_stream(current_stream)
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    _ = self.inner(sx, smu, st, scond, sdt)
            current_stream.wait_stream(capture_stream)
            torch.cuda.synchronize(device=x.device)

            # Capture single static graph
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                sout = self.inner(sx, smu, st, scond, sdt)

            # Replay once and confirm numerical parity
            graph.replay()
            torch.cuda.synchronize(device=x.device)
            max_diff = float((sout - ref_out).abs().max().item())
            if not torch.isfinite(sout).all() or max_diff > 5e-2:
                raise RuntimeError(f"Graph parity check failed (max_diff={max_diff:.5f})")

            entry = {
                "graph": graph,
                "sx": sx,
                "smu": smu,
                "st": st,
                "scond": scond,
                "sdt": sdt,
                "sout": sout,
                "max_diff": round(max_diff, 6),
            }
            self._graphs[sig] = entry
            print(
                f"[Groova Studio] CUDA Graph captured for FlowHead {tuple(x.shape)} "
                f"(dtype={x.dtype}, parity max_diff={max_diff:.6f})",
                flush=True,
            )
            return entry
        except Exception as exc:
            self._failed = True
            self._capture_error = f"{type(exc).__name__}: {exc}"
            print(f"[Groova Studio] CUDA Graph unavailable, falling back to eager: {self._capture_error}", flush=True)
            return None

    def forward(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        if self._failed or not x.is_cuda or torch.cuda.is_current_stream_capturing():
            return self.inner(x, mu, t, cond, dt)

        sig = self._sig(x, mu, t, cond, dt)
        entry = self._graphs.get(sig)
        if entry is None:
            entry = self._capture(x, mu, t, cond, dt, sig)
            if entry is None:
                return self.inner(x, mu, t, cond, dt)

        entry["sx"].copy_(x)
        entry["smu"].copy_(mu)
        entry["st"].copy_(t)
        entry["scond"].copy_(cond)
        entry["sdt"].copy_(dt)
        entry["graph"].replay()
        self.replays += 1
        return entry["sout"]


def install_solve_euler_scratch(feat_decoder: nn.Module) -> bool:
    """Reuse batched (2*B, ...) input buffers across Euler steps inside solve_euler."""
    if getattr(feat_decoder, "_groova_scratch_patched", False):
        return True
    orig_solve = feat_decoder.solve_euler

    def fast_solve_euler(
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        cond: torch.Tensor,
        cfg_value: float = 1.0,
        use_cfg_zero_star: bool = True,
        apg_switch_ratio: float = 1.0,
        apg_cfg_value=None,
        apg_eta: float = 0.0,
        apg_momentum: float = -0.5,
        apg_norm_threshold: float = 0.0,
        cond_mask=None,
    ):
        # Reuse upstream logic directly if CUDA Graph / non-CUDA isn't active
        if not x.is_cuda:
            return orig_solve(
                x=x,
                t_span=t_span,
                mu=mu,
                cond=cond,
                cfg_value=cfg_value,
                use_cfg_zero_star=use_cfg_zero_star,
                apg_switch_ratio=apg_switch_ratio,
                apg_cfg_value=apg_cfg_value,
                apg_eta=apg_eta,
                apg_momentum=apg_momentum,
                apg_norm_threshold=apg_norm_threshold,
                cond_mask=cond_mask,
            )

        from groova.model.flow_matching import MomentumBuffer

        t, _, dt = t_span[0], t_span[-1], t_span[0] - t_span[1]
        total_steps = len(t_span) - 1
        last_cfg_step = total_steps if apg_switch_ratio >= 1.0 else max(0, int(total_steps * apg_switch_ratio))
        apg_scale = cfg_value if apg_cfg_value is None else apg_cfg_value
        momentum_buffer = MomentumBuffer(apg_momentum) if last_cfg_step < total_steps else None

        history_noise = torch.randn_like(cond) if feat_decoder.history_noise_enabled else None
        zero_init_steps = max(1, int(len(t_span) * 0.04))

        b = x.size(0)
        x_in = x.new_zeros([2 * b, feat_decoder.in_channels, x.size(2)])
        mu_in = mu.new_zeros([2 * b, mu.size(1)])
        t_in = x.new_zeros([2 * b])
        dt_in = x.new_zeros([2 * b])
        cond_in = cond.new_zeros([2 * b, feat_decoder.in_channels, cond.size(2)])
        mu_in[:b] = mu

        for step in range(1, len(t_span)):
            if use_cfg_zero_star and step <= zero_init_steps:
                dphi_dt = torch.zeros_like(x)
            else:
                x_in[:b].copy_(x)
                x_in[b:].copy_(x)
                t_in.copy_(t.expand_as(t_in))
                if feat_decoder.mean_mode:
                    dt_in.copy_(dt.expand_as(dt_in))
                cond_t = feat_decoder.history_condition(cond, t, history_noise, cond_mask)
                cond_in[:b].copy_(cond_t)
                cond_in[b:].copy_(cond_t)

                pred_both = feat_decoder.estimator(x_in, mu_in, t_in, cond_in, dt_in)
                pred_cond, pred_uncond = torch.split(pred_both, [b, b], dim=0)

                if step > last_cfg_step:
                    dphi_dt = feat_decoder.apg_guidance(
                        pred_cond,
                        pred_uncond,
                        guidance_scale=apg_scale,
                        momentum_buffer=momentum_buffer,
                        eta=apg_eta,
                        norm_threshold=apg_norm_threshold,
                    )
                else:
                    if use_cfg_zero_star:
                        st_star = feat_decoder.optimized_scale(
                            pred_cond.view(b, -1), pred_uncond.view(b, -1)
                        ).view(b, *([1] * (pred_cond.dim() - 1)))
                    else:
                        st_star = 1.0
                    dphi_dt = pred_uncond * st_star + cfg_value * (pred_cond - pred_uncond * st_star)

            x = x - dt * dphi_dt
            t = t - dt
            if step < len(t_span) - 1:
                dt = t - t_span[step + 1]

        return x

    feat_decoder.solve_euler = fast_solve_euler
    feat_decoder._groova_scratch_patched = True
    return True


def ensure_target_dtype(pipe: Any, caps: dict[str, Any]) -> str | None:
    """Restore model.config.dtype (e.g. bfloat16) if load_state_dict(assign=True) left F32 weights.

    Keeps the MSVAE decoder in float32 for audio quality, matching upstream groova.py.
    """
    model = getattr(pipe, "model", None)
    cfg = getattr(model, "config", None)
    if model is None or cfg is None or not caps.get("cuda"):
        return None
    dtype_name = getattr(cfg, "dtype", None)
    if not dtype_name or not hasattr(torch, dtype_name):
        return None
    target_dtype = getattr(torch, dtype_name)
    if target_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        target_dtype = torch.float16
    try:
        curr_dtype = next(model.parameters()).dtype
    except StopIteration:
        return None
    if curr_dtype == target_dtype:
        return None
    msvae_ref = getattr(model, "msvae", None)
    model.msvae = None
    try:
        model.to(dtype=target_dtype)
    finally:
        model.msvae = msvae_ref
    torch.cuda.empty_cache()
    return f"cast {str(curr_dtype).replace('torch.', '')} -> {str(target_dtype).replace('torch.', '')}"


def apply_auto_optimizations(pipe: Any, caps: dict[str, Any], backend_used: str) -> dict[str, Any]:
    """Apply the best available runtime optimizations to a loaded GroovaMusic pipe."""
    dtype_note = ensure_target_dtype(pipe, caps)
    tf32 = enable_gpu_fast_math(caps)
    tier = caps["preferred_tier"]
    mask_cached = False
    scratch_patched = False
    cudagraph_enabled = False
    compiled_enabled = False
    active_tier = "sglang" if backend_used == "sglang" else "eager"
    notes: list[str] = []
    if dtype_note:
        notes.append(dtype_note)

    model = getattr(pipe, "model", None)
    feat_decoder = getattr(model, "feat_decoder", None) if model is not None else None
    estimator = getattr(feat_decoder, "estimator", None) if feat_decoder is not None else None

    if estimator is not None:
        mask_cached = install_history_mask_cache(estimator)
        if mask_cached:
            notes.append("cached history_mask")

    if feat_decoder is not None:
        scratch_patched = install_solve_euler_scratch(feat_decoder)
        if scratch_patched:
            notes.append("reused CFG scratch buffers")

    if backend_used == "sglang":
        notes.append("SGLang paged KV decode + FA2")
    elif estimator is not None and _is_compiled(estimator):
        compiled_enabled = True
        active_tier = "compile"
        notes.append("torch.compile active on FlowHead")
    elif estimator is not None and tier == "compile" and caps["cuda"] and caps["triton"]:
        try:
            feat_decoder.estimator = torch.compile(estimator, mode="reduce-overhead")
            compiled_enabled = True
            active_tier = "compile"
            notes.append("torch.compile(reduce-overhead) on FlowHead")
        except Exception as exc:
            notes.append(f"torch.compile skipped: {exc}")
            tier = "cudagraph"

    if (
        not compiled_enabled
        and estimator is not None
        and tier in ("cudagraph", "sglang")
        and caps["cuda"]
        and not isinstance(estimator, CUDAGraphFlowHead)
    ):
        feat_decoder.estimator = CUDAGraphFlowHead(estimator)
        cudagraph_enabled = True
        if backend_used != "sglang":
            active_tier = "cudagraph"
        notes.append("native CUDA Graph wrapper on FlowHead (captures on first run)")

    if tf32:
        notes.append("TF32 enabled")

    result = {
        **caps,
        "backend_used": backend_used,
        "active_tier": active_tier,
        "tf32": tf32,
        "mask_cached": mask_cached,
        "scratch_patched": scratch_patched,
        "cudagraph_enabled": cudagraph_enabled,
        "compiled_enabled": compiled_enabled,
        "notes": notes,
    }
    print(f"[Groova Studio] Auto-accel active: {active_tier} ({', '.join(notes)})", flush=True)
    return result
