"""Two-factor digital uplink encoding and per-layer residual feedback."""

import math
import struct
from dataclasses import dataclass
from typing import Optional

import torch


DENSE, FACTORS, ZERO = range(3)
ENCODINGS = ("dense", "factors", "zero")
RANK_HEADER = struct.Struct("<I")


@dataclass(frozen=True)
class FeedbackConfig:
    tau0: float = 0.90
    tau_min: float = 0.80
    tau_max: float = 0.99
    target: float = 0.20
    beta: float = 0.80
    eta: float = 0.50
    gamma: float = 0.25
    eps: float = 1e-12

    def __post_init__(self):
        if not 0 < self.tau_min <= self.tau0 <= self.tau_max <= 1:
            raise ValueError("Require 0 < tau_min <= tau0 <= tau_max <= 1.")
        if not (0 <= self.target <= 1 and 0 <= self.beta <= 1):
            raise ValueError("Require target and beta in [0, 1].")
        if not (0 <= self.eta < math.inf and 0 <= self.gamma < math.inf):
            raise ValueError("Require finite nonnegative feedback gains.")
        if not 0 < self.eps < math.inf:
            raise ValueError("Require finite positive eps.")


@dataclass(frozen=True)
class LayerFeedback:
    residual: torch.Tensor
    smoothed: float
    threshold: Optional[float]
    participations: int


def _tensor_bytes(tensor):
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    return flat.view(torch.uint8).numpy().tobytes()


def _read_tensor(payload, shape, template):
    if not payload:
        return template.new_empty(shape)
    return torch.frombuffer(bytearray(payload), dtype=template.dtype).reshape(shape).to(template.device)


@torch.no_grad()
def encode_update(tensor: torch.Tensor, threshold: Optional[float], *, compressible=True):
    """Return the wire payload and candidate rank before any dense fallback.

    The receiving model provides the shape and dtype. The wire format carries
    a one-byte mode and, for factors, a four-byte rank before the tensor data.
    """
    if threshold is None or not compressible or tensor.ndim < 2 or not tensor.is_floating_point():
        return bytes([DENSE]) + _tensor_bytes(tensor), None
    if not 0 < threshold <= 1:
        raise ValueError("Require an energy threshold in (0, 1].")
    if torch.count_nonzero(tensor).item() == 0:
        return bytes([ZERO]), 0

    rows = tensor.shape[0]
    matrix = tensor.reshape(rows, -1)
    if matrix.dtype in (torch.float16, torch.bfloat16):
        matrix = matrix.float()
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    if threshold == 1.0:
        # A small nonzero tail can disappear when the energy sum is rounded.
        rank = int(torch.count_nonzero(singular).item())
    else:
        # Power-of-two scaling keeps the squares in range without rounding
        # each singular value as division by the largest one would.
        singular64 = singular.to(torch.float64)
        _, exponent = torch.frexp(singular64[0])
        scale = torch.exp2(-exponent.clamp(-1022, 1022).to(torch.float64))
        energy = (singular64 * scale).square().cumsum(dim=0)
        fraction = energy / energy[-1]
        cutoff = torch.searchsorted(fraction, fraction.new_tensor(threshold), right=False)
        rank = min(int(cutoff.item()) + 1, singular.numel())

    cols = matrix.shape[1]
    factor_size = RANK_HEADER.size + rank * (rows + cols) * tensor.element_size()
    if factor_size >= tensor.numel() * tensor.element_size():
        return bytes([DENSE]) + _tensor_bytes(tensor), rank

    left = (u[:, :rank] * singular[:rank]).to(tensor.dtype)
    right = vh[:rank, :].to(tensor.dtype)
    payload = bytes([FACTORS]) + RANK_HEADER.pack(rank) + _tensor_bytes(left) + _tensor_bytes(right)
    return payload, rank


def decode_update(payload: bytes, template: torch.Tensor):
    """Decode a wire payload into the shared parameter shape and dtype."""
    if not payload:
        raise ValueError("Empty update payload.")
    mode = payload[0]
    if mode == ZERO:
        if len(payload) != 1:
            raise ValueError("Invalid zero update payload length.")
        return torch.zeros_like(template)
    if mode == DENSE:
        if len(payload) != 1 + template.numel() * template.element_size():
            raise ValueError("Invalid dense update payload length.")
        return _read_tensor(payload[1:], template.shape, template)
    if mode != FACTORS:
        raise ValueError(f"Unknown update encoding: {mode}")

    start = 1 + RANK_HEADER.size
    if len(payload) < start or template.ndim < 2 or template.numel() == 0:
        raise ValueError("Invalid factor header or parameter shape.")
    rank = RANK_HEADER.unpack_from(payload, 1)[0]
    rows = template.shape[0]
    cols = template.numel() // rows
    split = start + rows * rank * template.element_size()
    end = split + rank * cols * template.element_size()
    if not 1 <= rank <= min(rows, cols) or len(payload) != end:
        raise ValueError("Invalid factor rank or update payload length.")

    left = _read_tensor(payload[start:split], (rows, rank), template)
    right = _read_tensor(payload[split:], (rank, cols), template)
    if template.dtype in (torch.float16, torch.bfloat16):
        left, right = left.float(), right.float()
    return (left @ right).reshape(template.shape).to(template.dtype)


@torch.no_grad()
def feedback_step(delta: torch.Tensor, previous: Optional[LayerFeedback], config: FeedbackConfig,
                  *, threshold: Optional[float] = None):
    """Encode one participation and return the pending state and statistics.

    A scheduled threshold overrides the controller for this encoding. The
    returned next threshold is the controller's proposal for adaptive mode.
    """
    if previous is None:
        compensated = delta
        energy_threshold = config.tau0
    else:
        if previous.residual.shape != delta.shape:
            raise ValueError("Prior residual shape does not match the parameter update.")
        compensated = delta + previous.residual.to(delta)
        energy_threshold = previous.threshold
    if threshold is not None:
        energy_threshold = threshold
    if energy_threshold is None:
        raise ValueError("Adaptive feedback requires the threshold saved at the previous participation.")

    payload, rank = encode_update(compensated, energy_threshold)
    residual = compensated - decode_update(payload, delta)
    state, stats = update_feedback(delta, residual, previous, config)
    stats.update(candidate_rank=rank, encoding=ENCODINGS[payload[0]],
                 uplink_bytes=len(payload), energy_threshold=energy_threshold)
    return payload, state, stats


@torch.no_grad()
def update_feedback(delta: torch.Tensor, residual: torch.Tensor,
                    previous: Optional[LayerFeedback], config: FeedbackConfig):
    """Advance one layer's controller using the error of the actual transmitted update."""
    norm_dtype = torch.float64 if delta.dtype == torch.float64 else torch.float32
    residual_norm = torch.linalg.vector_norm(residual, dtype=norm_dtype).item()
    delta_norm = torch.linalg.vector_norm(delta, dtype=norm_dtype).item()
    relative = residual_norm / max(delta_norm + residual_norm, config.eps)
    if previous is None:
        smoothed, trend = relative, 0.0
    else:
        smoothed = config.beta * previous.smoothed + (1 - config.beta) * relative
        trend = smoothed - previous.smoothed

    proposal = config.tau0 + config.eta * (smoothed - config.target) + config.gamma * trend
    next_threshold = min(config.tau_max, max(config.tau_min, proposal))
    state = LayerFeedback(residual, smoothed, next_threshold,
                          1 if previous is None else previous.participations + 1)
    stats = {
        "relative_residual": relative,
        "smoothed_residual": smoothed,
        "residual_trend": trend,
        "next_threshold": next_threshold,
    }
    return state, stats
