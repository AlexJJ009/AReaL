# SPDX-License-Identifier: Apache-2.0
"""Online User Memory, User-Aware Critic prefix, and Loss Aggregation for multi-user PPO.

Implements the RL-native User-Aware PPO method for heterogeneous user pools:
1. Per-user dual-timescale OnlineUserMemory using sample-count-scaled async EMA
   (3 floats + 1 int per user: long_sr, short_sr, long_res_var, n).
2. Automatic template prefix injection for User-Aware Privileged Critic
   (composable with, and independent from, scenario-privileged critic).
3. Exact global-denominator loss aggregation (Methods 1 / 2 / 3) via actor-only
   post-normalization weights compatible with AReaL's ``loss_reduction='token_mean'``.
4. Stratified 1/K per-epoch dispatch with cross-epoch user rotation.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from areal.infra.rpc.rtensor import RTensor

VALID_USER_SAMPLING_MODES = frozenset({"stratified", "random", "group_mixed"})
VALID_USER_LOSS_AGG_MODES = frozenset(
    {
        "none",
        "user_bal",
        "user_ema_len",
        "user_seq",
        "turn_mean",
        "turn_sqrt",
        "batch_turn_sqrt",
        "user_weight",
        "user_high_sr",
        "user_dro",
        "traj_huber",
        "both",
    }
)
_TURN_LEVEL_LOSS_AGG_MODES = frozenset({"turn_mean", "turn_sqrt", "batch_turn_sqrt"})
_SUCCESS_THRESHOLD = 1.0 - 1e-6


def _extract_turn_token_spans(
    rolled_mask_row: torch.Tensor,
    rolled_turn_ids_row: torch.Tensor | None = None,
) -> list[list[int]]:
    """Partition active rolled-mask positions of one trajectory into Actor turns.

    Aligns with ``PPOActor._compute_advantages`` where ``loss_mask`` and ``turn_ids``
    are shifted left by 1 (``shifts=-1``). When ``rolled_turn_ids_row`` is present,
    active tokens with non-negative ``turn_id`` are grouped by ``turn_id`` in
    first-seen order (any synthetic active token with ``turn_id < 0`` forms
    contiguous fallback spans so ``sum(len(s)) == active_count`` always holds).
    When ``rolled_turn_ids_row`` is absent, maximal contiguous runs of
    ``rolled_mask_row > 0`` define Actor turns.
    """
    active_idx = torch.nonzero(rolled_mask_row > 0, as_tuple=False).squeeze(-1).tolist()
    if not active_idx:
        return []
    if rolled_turn_ids_row is None:
        spans: list[list[int]] = [[active_idx[0]]]
        for pos in active_idx[1:]:
            if pos == spans[-1][-1] + 1:
                spans[-1].append(pos)
            else:
                spans.append([pos])
        return spans

    tids = rolled_turn_ids_row.tolist()
    spans = []
    tid_to_span_idx: dict[int, int] = {}
    prev_neg_pos: int | None = None
    for pos in active_idx:
        tid = int(tids[pos])
        if tid >= 0:
            prev_neg_pos = None
            span_idx = tid_to_span_idx.get(tid)
            if span_idx is None:
                tid_to_span_idx[tid] = len(spans)
                spans.append([pos])
            else:
                spans[span_idx].append(pos)
        else:
            if prev_neg_pos is not None and pos == prev_neg_pos + 1:
                spans[-1].append(pos)
            else:
                spans.append([pos])
            prev_neg_pos = pos
    return spans


@dataclass(frozen=True)
class UserPoolEntry:
    """One user simulator endpoint in a heterogeneous user pool."""

    name: str
    user_llm: str
    user_llm_base_url: str
    user_llm_api_key_env: str = "TAU2_LOCAL_USER_API_KEY"
    user_llm_args: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], index: int) -> UserPoolEntry:
        if not isinstance(raw, Mapping):
            raise ValueError(f"user_pool[{index}] must be a mapping")
        name = str(raw.get("name") or f"user_{index}").strip()
        user_llm = str(raw.get("user_llm") or "").strip()
        base_url = str(raw.get("user_llm_base_url") or "").strip()
        api_key_env = str(
            raw.get("user_llm_api_key_env") or "TAU2_LOCAL_USER_API_KEY"
        ).strip()
        llm_args = raw.get("user_llm_args") or {}
        if not name:
            raise ValueError(f"user_pool[{index}].name must be non-empty")
        if not user_llm:
            raise ValueError(f"user_pool[{index}].user_llm must be non-empty")
        if not base_url:
            raise ValueError(f"user_pool[{index}].user_llm_base_url must be non-empty")
        if not api_key_env:
            raise ValueError(
                f"user_pool[{index}].user_llm_api_key_env must be non-empty"
            )
        if not isinstance(llm_args, Mapping):
            raise ValueError(f"user_pool[{index}].user_llm_args must be a mapping")
        return cls(
            name=name,
            user_llm=user_llm,
            user_llm_base_url=base_url,
            user_llm_api_key_env=api_key_env,
            user_llm_args=deepcopy(dict(llm_args)),
        )


def normalize_user_pool(
    raw_pool: Sequence[Mapping[str, Any]] | None,
) -> list[UserPoolEntry]:
    """Validate and materialize a user pool specification."""
    if not raw_pool:
        return []
    entries = [UserPoolEntry.from_mapping(item, i) for i, item in enumerate(raw_pool)]
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate user names in user_pool: {names}")
    return entries


class EpochStratifiedUserDataset:
    """Dataset wrapper assigning user_id per episode with 1/K stratified dispatch.

    In ``stratified`` mode:
    - Across epochs ``e = 0, 1, ...``, base task ``i`` rotates across users via
      ``(i + e) % K`` so every task interacts with every user equally over time.
    - Within each epoch, each user's assigned tasks are shuffled independently and
      interleaved round-robin ``(u=0, u=1, ..., u=K-1, u=0, ...)``, so any
      contiguous dispatched window has exact 1/K quotas without blocking async
      completion order.

    In ``group_mixed`` mode:
    - Prompts still rotate starting user across epochs as in ``stratified`` mode;
      inside each prompt's GRPO rollout group (``n_samples > 1``), the workflow
      cycles ``(user_id + sample_idx) % K`` across the pool (SCOPE-style within-group
      simulator mixing).

    In ``random`` mode:
    - Each row in epoch ``e`` receives a deterministic pseudo-random user in
      ``[0, K)`` seeded by ``(seed, epoch)``.
    """

    def __init__(
        self,
        base_dataset: Any,
        *,
        num_users: int,
        mode: str = "stratified",
        seed: int = 42,
        epoch: int = 0,
    ) -> None:
        if num_users < 1:
            raise ValueError("num_users must be positive")
        if mode not in VALID_USER_SAMPLING_MODES:
            raise ValueError(
                f"Unsupported user_sampling={mode!r}, expected one of "
                f"{sorted(VALID_USER_SAMPLING_MODES)}"
            )
        self.base_dataset = base_dataset
        self.num_users = int(num_users)
        self.mode = mode
        self.seed = int(seed)
        self.epoch = -1
        self._order: list[tuple[int, int]] = []
        self.set_epoch(epoch)

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch == self.epoch:
            return
        self.epoch = epoch
        n = len(self.base_dataset)
        k = self.num_users
        if self.mode in ("stratified", "group_mixed"):
            buckets: list[list[int]] = [[] for _ in range(k)]
            for idx in range(n):
                u = (idx + epoch) % k
                buckets[u].append(idx)
            for u in range(k):
                rng = random.Random(self.seed + 1009 * epoch + 37 * u)
                rng.shuffle(buckets[u])
            order: list[tuple[int, int]] = []
            max_len = max((len(b) for b in buckets), default=0)
            for pos in range(max_len):
                for u in range(k):
                    if pos < len(buckets[u]):
                        order.append((buckets[u][pos], u))
            self._order = order
        else:
            indices = list(range(n))
            rng = random.Random(self.seed + 1009 * epoch)
            rng.shuffle(indices)
            self._order = [(idx, rng.randrange(k)) for idx in indices]

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        base_idx, user_id = self._order[index]
        row = dict(self.base_dataset[base_idx])
        row["user_id"] = user_id
        return row


@dataclass
class UserMemoryState:
    """Compact RL-native state per user: 4 floats + 1 int."""

    long_sr: float = 0.0
    short_sr: float = 0.0
    long_res_var: float = 0.0
    long_asst_tokens: float = 0.0
    n: int = 0


class OnlineUserMemory:
    """Online dual-timescale user memory and User-Aware PPO loss aggregator."""

    def __init__(
        self,
        user_names: Sequence[str],
        *,
        window_long: float = 200.0,
        window_short: float = 32.0,
        shrink_n0: float = 10.0,
        ev_eps: float = 1e-4,
        lambda_p: float = 1.0,
        weight_delta: float = 0.5,
        weight_floor: float = 0.20,
        weight_tau: float = 0.10,
        eta_warmup_steps: int = 10,
        loss_agg_mode: str = "none",
        eta_in_denom: bool = False,
        default_prior_sr: float = 0.5,
        seq_min_tokens: int = 0,
        turn_min_tokens: int = 64,
        ema_len_clip_min: float = 0.5,
        ema_len_clip_max: float = 2.0,
    ) -> None:
        if not user_names:
            raise ValueError("user_names must be non-empty")
        if window_long <= 0 or window_short <= 0:
            raise ValueError("EMA windows must be positive")
        if (
            shrink_n0 < 0
            or ev_eps <= 0
            or weight_delta <= 0
            or lambda_p < 0
            or weight_floor < 0
            or weight_tau <= 0
        ):
            raise ValueError("Invalid OnlineUserMemory hyperparameters")
        if eta_warmup_steps < 0:
            raise ValueError("eta_warmup_steps must be non-negative")
        if (
            isinstance(seq_min_tokens, bool)
            or not isinstance(seq_min_tokens, int)
            or seq_min_tokens < 0
        ):
            raise ValueError("seq_min_tokens must be a non-negative integer")
        if (
            isinstance(turn_min_tokens, bool)
            or not isinstance(turn_min_tokens, int)
            or turn_min_tokens < 0
        ):
            raise ValueError("turn_min_tokens must be a non-negative integer")
        if (
            isinstance(ema_len_clip_min, bool)
            or isinstance(ema_len_clip_max, bool)
            or not math.isfinite(float(ema_len_clip_min))
            or not math.isfinite(float(ema_len_clip_max))
            or float(ema_len_clip_min) <= 0.0
            or float(ema_len_clip_min) > 1.0
            or float(ema_len_clip_max) < 1.0
        ):
            raise ValueError(
                "ema_len_clip_min/max must satisfy 0 < ema_len_clip_min <= 1.0 <= ema_len_clip_max"
            )
        if loss_agg_mode not in VALID_USER_LOSS_AGG_MODES:
            raise ValueError(
                f"Unsupported loss_agg_mode={loss_agg_mode!r}, expected one of "
                f"{sorted(VALID_USER_LOSS_AGG_MODES)}"
            )
        self.user_names = [str(name) for name in user_names]
        self.window_long = float(window_long)
        self.window_short = float(window_short)
        self.shrink_n0 = float(shrink_n0)
        self.ev_eps = float(ev_eps)
        self.lambda_p = float(lambda_p)
        self.weight_delta = float(weight_delta)
        self.weight_floor = float(weight_floor)
        self.weight_tau = float(weight_tau)
        self.eta_warmup_steps = int(eta_warmup_steps)
        self.loss_agg_mode = loss_agg_mode
        self.eta_in_denom = bool(eta_in_denom)
        self.default_prior_sr = float(default_prior_sr)
        self.seq_min_tokens = int(seq_min_tokens)
        self.turn_min_tokens = int(turn_min_tokens)
        self.ema_len_clip_min = float(ema_len_clip_min)
        self.ema_len_clip_max = float(ema_len_clip_max)

        self.step: int = 0
        self.states: dict[int, UserMemoryState] = {
            uid: UserMemoryState() for uid in range(len(self.user_names))
        }

    def user_name(self, uid: int) -> str:
        if 0 <= uid < len(self.user_names):
            return self.user_names[uid]
        return f"user_{uid}"

    def _ensure_user(self, uid: int) -> UserMemoryState:
        if uid not in self.states:
            self.states[uid] = UserMemoryState()
        return self.states[uid]

    def global_mean_sr(self) -> float:
        total_n = sum(st.n for st in self.states.values())
        if total_n <= 0:
            return self.default_prior_sr
        weighted = sum(st.n * st.long_sr for st in self.states.values() if st.n > 0)
        return weighted / total_n

    def shrunk_long_sr(self, uid: int) -> float:
        st = self._ensure_user(uid)
        prior = self.global_mean_sr()
        if st.n <= 0:
            return prior
        if self.shrink_n0 <= 0:
            return st.long_sr
        return (st.n * st.long_sr + self.shrink_n0 * prior) / (st.n + self.shrink_n0)

    def shrunk_short_sr(self, uid: int) -> float:
        st = self._ensure_user(uid)
        prior = self.global_mean_sr()
        if st.n <= 0:
            return prior
        if self.shrink_n0 <= 0:
            return st.short_sr
        return (st.n * st.short_sr + self.shrink_n0 * prior) / (st.n + self.shrink_n0)

    def explained_variance(self, uid: int) -> float:
        """Compute explained variance consistently from raw user stats, shrunk toward 0 at cold start."""
        st = self._ensure_user(uid)
        if st.n <= 0:
            return 0.0
        p = st.long_sr
        denom = p * (1.0 - p) + self.ev_eps
        raw_ev = max(0.0, min(1.0, 1.0 - st.long_res_var / denom))
        if self.shrink_n0 <= 0:
            return raw_ev
        return (st.n / (st.n + self.shrink_n0)) * raw_ev

    def user_score(self, uid: int) -> float:
        ev = self.explained_variance(uid)
        delta_p = max(0.0, self.shrunk_short_sr(uid) - self.shrunk_long_sr(uid))
        return ev + self.lambda_p * delta_p

    def update_user(
        self,
        uid: int,
        rewards: Sequence[float],
        residuals_sq: Sequence[float],
        token_counts: Sequence[int | float] | None = None,
    ) -> None:
        """Update one user's dual-timescale memory with async count-scaled EMA."""
        m = len(rewards)
        if m == 0:
            return
        if len(residuals_sq) != m:
            raise ValueError("rewards and residuals_sq length mismatch")
        if token_counts is not None and len(token_counts) != m:
            raise ValueError("rewards and token_counts length mismatch")
        st = self._ensure_user(uid)
        batch_sr = sum(rewards) / m
        batch_res_var = sum(residuals_sq) / m
        batch_asst_tokens = (
            sum(float(t) for t in token_counts) / m
            if token_counts is not None
            else None
        )
        if st.n == 0:
            st.long_sr = batch_sr
            st.short_sr = batch_sr
            st.long_res_var = batch_res_var
            if batch_asst_tokens is not None and batch_asst_tokens > 0.0:
                st.long_asst_tokens = batch_asst_tokens
            st.n = m
            return
        alpha_l = 1.0 - math.exp(-m / self.window_long)
        alpha_s = 1.0 - math.exp(-m / self.window_short)
        st.long_sr = (1.0 - alpha_l) * st.long_sr + alpha_l * batch_sr
        st.short_sr = (1.0 - alpha_s) * st.short_sr + alpha_s * batch_sr
        st.long_res_var = (1.0 - alpha_l) * st.long_res_var + alpha_l * batch_res_var
        if batch_asst_tokens is not None and batch_asst_tokens > 0.0:
            if st.long_asst_tokens <= 0.0:
                st.long_asst_tokens = batch_asst_tokens
            else:
                st.long_asst_tokens = (
                    1.0 - alpha_l
                ) * st.long_asst_tokens + alpha_l * batch_asst_tokens
        st.n += m

    def render_critic_memory_prefix(
        self, uid: int, *, include_user_name: bool = True
    ) -> str:
        """Render causal step-(k-1) online user memory as a Critic-only system block."""
        st = self._ensure_user(uid)
        p_long = self.shrunk_long_sr(uid)
        p_short = self.shrunk_short_sr(uid)
        delta_p = p_short - p_long
        ev = self.explained_variance(uid)
        lines = ["<|im_start|>system", "<user_memory>"]
        if include_user_name:
            lines.append(f"user_name: {self.user_name(uid)}")
        lines.extend(
            [
                f"interactions: {st.n}",
                f"long_term_success_rate: {p_long:.4f}",
                f"short_term_success_rate: {p_short:.4f}",
                f"learning_progress_delta: {delta_p:+.4f}",
                f"critic_explained_variance: {ev:.4f}",
                "</user_memory><|im_end|>\n",
            ]
        )
        return "\n".join(lines)

    def attach_critic_memory_prefix(
        self,
        groups: list[dict[str, Any]],
        tokenizer: Any,
        *,
        include_user_name: bool = True,
        shuffle_rng: random.Random | None = None,
    ) -> list[RTensor]:
        """Prepend tokenized user-memory prefix to each group's critic prefix transport.

        If ``critic_user_scenario`` already populated ``critic_prefix_input_ids``,
        the memory block is prepended ahead of the scenario block so both switches
        compose cleanly for 2x2 ablations. Returns any superseded ``RTensor`` handles
        so the caller can free remote worker shards without leaking storage.
        """
        prefix_cache: dict[int, list[int]] = {}
        superseded: list[RTensor] = []
        # Render from the pre-batch snapshot. Only complete memory blocks move,
        # never the trajectory, its true user ID, or its scenario prefix.
        blocks: list[list[int]] = []
        group_ends: list[int] = []
        for group in groups:
            uids = (
                RTensor.localize(group["user_id"]).tolist()
                if "user_id" in group
                else [0] * int(group["input_ids"].shape[0])
            )
            for uid in uids:
                uid_int = int(uid)
                if uid_int not in prefix_cache:
                    text = self.render_critic_memory_prefix(
                        uid_int, include_user_name=include_user_name
                    )
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    if not ids:
                        raise ValueError("Empty user memory prefix tokenization")
                    prefix_cache[uid_int] = ids
                blocks.append(prefix_cache[uid_int])
            group_ends.append(len(blocks))

        if shuffle_rng is not None:
            shuffle_rng.shuffle(blocks)
        offset = 0
        for group, end in zip(groups, group_ends, strict=True):
            mem_seqs = blocks[offset:end]
            offset = end
            if "critic_prefix_input_ids" in group:
                raw_ids = group["critic_prefix_input_ids"]
                raw_lens = group["critic_prefix_lengths"]
                if isinstance(raw_ids, RTensor):
                    superseded.append(raw_ids)
                if isinstance(raw_lens, RTensor):
                    superseded.append(raw_lens)
                existing_ids = RTensor.localize(raw_ids)
                existing_lens = RTensor.localize(raw_lens)
                combined: list[list[int]] = []
                for row_i, mem_ids in enumerate(mem_seqs):
                    ex_len = int(existing_lens[row_i].item())
                    ex_ids = existing_ids[row_i, :ex_len].tolist()
                    combined.append(mem_ids + ex_ids)
            else:
                combined = mem_seqs

            max_len = max(len(seq) for seq in combined)
            padded = torch.zeros((len(combined), max_len), dtype=torch.long)
            lengths = torch.zeros((len(combined),), dtype=torch.long)
            for row_i, seq in enumerate(combined):
                padded[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                lengths[row_i] = len(seq)
            group["critic_prefix_input_ids"] = padded
            group["critic_prefix_lengths"] = lengths
        return superseded

    def compute_turn_weights(
        self,
        *,
        user_ids: Sequence[int],
        rewards: Sequence[float],
        residuals: Sequence[float],
        token_counts: Sequence[int],
        is_valid: Sequence[bool],
        turn_lengths: Sequence[Sequence[int]] | None = None,
        ema_tokens_override: Mapping[int, float] | None = None,
    ) -> tuple[
        list[float], list[list[float]], dict[int, float], dict[int, list[float]]
    ]:
        """Compute exact post-adv_norm actor weights (trajectory & per-turn) for the batch.

        Returns ``(c_weights, turn_c_weights, w_by_user, etas_by_user)``.
        With ``loss_reduction='token_mean'``, AReaL divides by ``N_total``.
        For turn-level modes (``turn_mean`` and ``turn_sqrt``), each Actor turn ``m``
        of length ``L_{i,m}`` receives per-token multiplier
        ``c_{i,m} = w_u * (N_total / D_u) * u_{i,m}`` where
        ``u_{i,m} = 1 / max(L_{i,m}, turn_min_tokens)`` (``turn_mean``) or
        ``1 / sqrt(max(L_{i,m}, turn_min_tokens))`` (``turn_sqrt``), and
        ``D_u = sum_{i in B_u} sum_m L_{i,m} * u_{i,m}``, cancelling ``N_total``
        exactly across all FSDP DP ranks and FFD-packed microbatches.
        """
        n_items = len(user_ids)
        c_weights = [0.0] * n_items
        turn_c_weights: list[list[float]] = [[] for _ in range(n_items)]

        by_user: dict[int, list[int]] = defaultdict(list)
        n_total = 0
        for i in range(n_items):
            if not is_valid[i] or token_counts[i] <= 0:
                continue
            by_user[int(user_ids[i])].append(i)
            n_total += int(token_counts[i])

        present_users = sorted(by_user.keys())
        if not present_users or n_total <= 0:
            return c_weights, turn_c_weights, {}, {}

        if self.loss_agg_mode == "none":
            for u in present_users:
                for i in by_user[u]:
                    c_weights[i] = 1.0
                    turn_c_weights[i] = [1.0]
            w_by_user = {
                u: sum(token_counts[i] for i in by_user[u]) / n_total
                for u in present_users
            }
            etas_by_user = {u: [1.0] * len(by_user[u]) for u in present_users}
            return c_weights, turn_c_weights, w_by_user, etas_by_user

        # 1. Outer user weights w_u (sum to 1 over users present in this batch).
        if self.loss_agg_mode in ("user_weight", "both"):
            raw_w = {u: self.user_score(u) + self.weight_delta for u in present_users}
            denom_w = sum(raw_w.values())
            w_by_user = {u: raw_w[u] / denom_w for u in present_users}
        elif self.loss_agg_mode in ("user_high_sr", "user_dro"):
            k_present = len(present_users)
            if k_present == 1:
                w_by_user = {present_users[0]: 1.0}
            else:
                if self.weight_floor * k_present >= 1.0:
                    raise ValueError(
                        f"weight_floor={self.weight_floor} * num_users={k_present} "
                        "must be strictly less than 1.0"
                    )
                scores = {
                    u: (
                        self.shrunk_long_sr(u)
                        if self.loss_agg_mode == "user_high_sr"
                        else 1.0 - self.shrunk_long_sr(u)
                    )
                    for u in present_users
                }
                max_s = max(scores.values())
                exps = {
                    u: math.exp((s - max_s) / self.weight_tau)
                    for u, s in scores.items()
                }
                denom_e = sum(exps.values())
                rem = 1.0 - k_present * self.weight_floor
                w_by_user = {
                    u: self.weight_floor + rem * (exps[u] / denom_e)
                    for u in present_users
                }
        else:
            inv_k = 1.0 / len(present_users)
            w_by_user = {u: inv_k for u in present_users}

        # 2. Inner trajectory weights eta_i.
        use_huber = (
            self.loss_agg_mode in ("traj_huber", "both")
            and self.step >= self.eta_warmup_steps
        )
        etas_by_user: dict[int, list[float]] = {}
        eta_by_idx: dict[int, float] = {}
        for u in present_users:
            st = self._ensure_user(u)
            bar_e = math.sqrt(max(st.long_res_var, self.ev_eps))
            u_etas: list[float] = []
            for i in by_user[u]:
                if use_huber and rewards[i] < _SUCCESS_THRESHOLD:
                    abs_e = abs(residuals[i])
                    eta = bar_e / max(abs_e, bar_e)
                else:
                    eta = 1.0
                u_etas.append(eta)
                eta_by_idx[i] = eta
            etas_by_user[u] = u_etas

        # 3. Combine into global-denominator actor multiplier c_i (or per-turn c_{i,m}).
        t_floor = max(self.turn_min_tokens, 1)
        if self.loss_agg_mode == "batch_turn_sqrt":
            tls_by_idx: dict[int, list[int]] = {}
            u_factors_by_idx: dict[int, list[float]] = {}
            d_u_by_user: dict[int, float] = {}
            for u in present_users:
                d_u = 0.0
                for i in by_user[u]:
                    tc_i = int(token_counts[i])
                    if (
                        turn_lengths is not None
                        and i < len(turn_lengths)
                        and turn_lengths[i]
                    ):
                        tls = [int(x) for x in turn_lengths[i] if int(x) > 0]
                        if sum(tls) != tc_i:
                            raise ValueError(
                                f"sum(turn_lengths[{i}])={sum(tls)} != token_counts[{i}]={tc_i}"
                            )
                    else:
                        tls = [tc_i]
                    ufs = [1.0 / math.sqrt(float(max(lm, t_floor))) for lm in tls]
                    tls_by_idx[i] = tls
                    u_factors_by_idx[i] = ufs
                    d_u += sum(
                        eta_by_idx[i] * lm * uf for lm, uf in zip(tls, ufs, strict=True)
                    )
                d_u_by_user[u] = d_u
            d_batch = sum(d_u_by_user.values())
            if d_batch <= 0.0:
                return c_weights, turn_c_weights, {}, etas_by_user
            w_by_user = {u: d_u_by_user[u] / d_batch for u in present_users}
            scale_b = n_total / d_batch
            for u in present_users:
                for i in by_user[u]:
                    tls = tls_by_idx[i]
                    tcws = [scale_b * eta_by_idx[i] * uf for uf in u_factors_by_idx[i]]
                    turn_c_weights[i] = tcws
                    c_weights[i] = sum(
                        lm * cw for lm, cw in zip(tls, tcws, strict=True)
                    ) / float(token_counts[i])
            return c_weights, turn_c_weights, w_by_user, etas_by_user

        for u in present_users:
            idxs = by_user[u]
            w_u = w_by_user[u]
            if self.loss_agg_mode == "user_seq":
                m_u = len(idxs)
                for i in idxs:
                    eff_t = max(token_counts[i], self.seq_min_tokens)
                    cw = w_u * (1.0 / m_u) * (n_total / eff_t)
                    c_weights[i] = cw
                    turn_c_weights[i] = [cw]
            elif self.loss_agg_mode in _TURN_LEVEL_LOSS_AGG_MODES:
                tls_by_idx: dict[int, list[int]] = {}
                u_factors_by_idx: dict[int, list[float]] = {}
                d_u = 0.0
                for i in idxs:
                    tc_i = int(token_counts[i])
                    if (
                        turn_lengths is not None
                        and i < len(turn_lengths)
                        and turn_lengths[i]
                    ):
                        tls = [int(x) for x in turn_lengths[i] if int(x) > 0]
                        if sum(tls) != tc_i:
                            raise ValueError(
                                f"sum(turn_lengths[{i}])={sum(tls)} != token_counts[{i}]={tc_i}"
                            )
                    else:
                        tls = [tc_i]
                    if self.loss_agg_mode == "turn_mean":
                        ufs = [1.0 / float(max(lm, t_floor)) for lm in tls]
                    else:
                        ufs = [1.0 / math.sqrt(float(max(lm, t_floor))) for lm in tls]
                    tls_by_idx[i] = tls
                    u_factors_by_idx[i] = ufs
                    d_u += sum(
                        eta_by_idx[i] * lm * uf for lm, uf in zip(tls, ufs, strict=True)
                    )
                if d_u <= 0.0:
                    continue
                scale_u = w_u * (n_total / d_u)
                for i in idxs:
                    tls = tls_by_idx[i]
                    tcws = [scale_u * eta_by_idx[i] * uf for uf in u_factors_by_idx[i]]
                    turn_c_weights[i] = tcws
                    c_weights[i] = sum(
                        lm * cw for lm, cw in zip(tls, tcws, strict=True)
                    ) / float(token_counts[i])
            elif self.loss_agg_mode == "user_ema_len":
                m_u = len(idxs)
                d_u = float(sum(token_counts[i] for i in idxs))
                if d_u <= 0 or m_u <= 0:
                    continue
                batch_mean = d_u / m_u
                ema_len = (
                    float(ema_tokens_override.get(u, 0.0))
                    if ema_tokens_override is not None
                    else self._ensure_user(u).long_asst_tokens
                )
                if ema_len > 0.0:
                    ratio = batch_mean / ema_len
                    scale = max(
                        self.ema_len_clip_min, min(self.ema_len_clip_max, ratio)
                    )
                else:
                    scale = 1.0
                for i in idxs:
                    cw = w_u * eta_by_idx[i] * scale * (n_total / d_u)
                    c_weights[i] = cw
                    turn_c_weights[i] = [cw]
            else:
                if self.eta_in_denom:
                    d_u = sum(eta_by_idx[i] * token_counts[i] for i in idxs)
                else:
                    d_u = float(sum(token_counts[i] for i in idxs))
                if d_u <= 0:
                    continue
                for i in idxs:
                    cw = w_u * eta_by_idx[i] * (n_total / d_u)
                    c_weights[i] = cw
                    turn_c_weights[i] = [cw]

        return c_weights, turn_c_weights, w_by_user, etas_by_user

    def compute_weights(
        self,
        *,
        user_ids: Sequence[int],
        rewards: Sequence[float],
        residuals: Sequence[float],
        token_counts: Sequence[int],
        is_valid: Sequence[bool],
        turn_lengths: Sequence[Sequence[int]] | None = None,
        ema_tokens_override: Mapping[int, float] | None = None,
    ) -> tuple[list[float], dict[int, float], dict[int, list[float]]]:
        """Compute exact post-adv_norm trajectory summary weights c_i for the global batch."""
        c_weights, _, w_by_user, etas_by_user = self.compute_turn_weights(
            user_ids=user_ids,
            rewards=rewards,
            residuals=residuals,
            token_counts=token_counts,
            is_valid=is_valid,
            turn_lengths=turn_lengths,
            ema_tokens_override=ema_tokens_override,
        )
        return c_weights, w_by_user, etas_by_user

    def process_batch(
        self, groups: list[dict[str, torch.Tensor | RTensor]]
    ) -> dict[str, float]:
        """Observe fresh critic values, update OnlineUserMemory, and attach actor weights."""
        flat_user_ids: list[int] = []
        flat_rewards: list[float] = []
        flat_mean_v: list[float] = []
        flat_residuals: list[float] = []
        flat_tokens: list[int] = []
        flat_total_tokens: list[int] = []
        flat_valid: list[bool] = []
        flat_turn_spans: list[list[list[int]]] = []
        flat_turn_lengths: list[list[int]] = []
        flat_behavior: dict[str, list[float]] = {
            "zero_write": [],
            "empty_msg": [],
            "non_stop": [],
            "transfer": [],
        }
        has_behavior: dict[str, bool] = {k: False for k in flat_behavior}
        group_rows: list[tuple[dict[str, Any], int, int]] = []

        by_user_obs: dict[int, list[tuple[float, float, int]]] = defaultdict(list)

        for group in groups:
            padding_t = RTensor.localize(group.get("is_padding"))
            bs = int(group["input_ids"].shape[0])
            start = len(flat_user_ids)
            group_rows.append((group, start, bs))

            if padding_t is not None:
                is_pad = padding_t.bool().any(-1).tolist()
                if all(is_pad):
                    for _ in range(bs):
                        flat_user_ids.append(0)
                        flat_rewards.append(0.0)
                        flat_mean_v.append(0.0)
                        flat_residuals.append(0.0)
                        flat_tokens.append(0)
                        flat_total_tokens.append(0)
                        flat_valid.append(False)
                        flat_turn_spans.append([])
                        flat_turn_lengths.append([])
                        for bk in flat_behavior:
                            flat_behavior[bk].append(0.0)
                    continue
            else:
                is_pad = [False] * bs

            keys = ["rewards", "loss_mask"]
            if "attention_mask" in group:
                keys.append("attention_mask")
            if "values" in group:
                keys.append("values")
            if "user_id" in group:
                keys.append("user_id")
            if "turn_ids" in group:
                keys.append("turn_ids")
            for bk, tkey in (
                ("zero_write", "ep_zero_write"),
                ("empty_msg", "ep_empty_msg"),
                ("non_stop", "ep_non_stop"),
                ("transfer", "ep_transfer"),
            ):
                if tkey in group:
                    keys.append(tkey)
                    has_behavior[bk] = True
            local = RTensor.localize({k: group[k] for k in keys})

            # Align with PPOActor._compute_advantages: loss_mask is rolled left by 1
            # so position t marks the token whose value estimate is values[:, t].
            rolled_mask = torch.roll(local["loss_mask"].float(), shifts=-1, dims=-1)
            if "turn_ids" in local:
                rolled_tids = torch.roll(local["turn_ids"].long(), shifts=-1, dims=-1)
                rolled_tids[:, -1] = -1
            else:
                rolled_tids = None
            tok_counts = (rolled_mask > 0).float().sum(-1)
            if "attention_mask" in local:
                tot_counts = local["attention_mask"].float().sum(-1)
            else:
                tot_counts = torch.full(
                    (bs,), float(local["loss_mask"].shape[-1]), dtype=torch.float32
                )
            rewards_t = local["rewards"].float().reshape(-1)
            uids_t = (
                local["user_id"].long().reshape(-1)
                if "user_id" in local
                else torch.zeros(bs, dtype=torch.long)
            )
            if "values" in local:
                vals = local["values"].float()
                mean_v = (vals * rolled_mask).sum(-1) / tok_counts.clamp(min=1.0)
            else:
                mean_v = torch.zeros(bs, dtype=torch.float32)

            beh_tensors = {}
            for bk, tkey in (
                ("zero_write", "ep_zero_write"),
                ("empty_msg", "ep_empty_msg"),
                ("non_stop", "ep_non_stop"),
                ("transfer", "ep_transfer"),
            ):
                if tkey in local:
                    beh_tensors[bk] = local[tkey].float().reshape(-1)

            for r in range(bs):
                uid = int(uids_t[r].item())
                rew = float(rewards_t[r].item())
                mv = float(mean_v[r].item())
                tc = int(round(float(tok_counts[r].item())))
                tot_c = int(round(float(tot_counts[r].item())))
                res = rew - mv
                valid = (not is_pad[r]) and (tc > 0)
                flat_user_ids.append(uid)
                flat_rewards.append(rew)
                flat_mean_v.append(mv)
                flat_residuals.append(res)
                flat_tokens.append(tc)
                flat_total_tokens.append(tot_c)
                flat_valid.append(valid)
                if valid:
                    spans = _extract_turn_token_spans(
                        rolled_mask[r],
                        rolled_tids[r] if rolled_tids is not None else None,
                    )
                    flat_turn_spans.append(spans)
                    flat_turn_lengths.append([len(sp) for sp in spans])
                else:
                    flat_turn_spans.append([])
                    flat_turn_lengths.append([])
                for bk in flat_behavior:
                    flat_behavior[bk].append(
                        float(beh_tensors[bk][r].item()) if bk in beh_tensors else 0.0
                    )
                if valid:
                    by_user_obs[uid].append((rew, res * res, tc))

        # Snapshot causal step-(k-1) per-user EMA assistant token length before step k update
        # so user_ema_len denominator is strictly independent of current batch sampled lengths.
        prev_ema_tokens = {
            uid: self._ensure_user(uid).long_asst_tokens for uid in by_user_obs
        }

        # Update online memory with step k observations (detached rewards, values & token counts).
        for uid, obs in by_user_obs.items():
            self.update_user(
                uid,
                [r for r, _, _ in obs],
                [e2 for _, e2, _ in obs],
                token_counts=[tc for _, _, tc in obs],
            )

        c_weights, turn_c_weights, w_by_user, etas_by_user = self.compute_turn_weights(
            user_ids=flat_user_ids,
            rewards=flat_rewards,
            residuals=flat_residuals,
            token_counts=flat_tokens,
            is_valid=flat_valid,
            turn_lengths=flat_turn_lengths,
            ema_tokens_override=prev_ema_tokens,
        )

        # Attach actor-only weights only when loss aggregation is active.
        if self.loss_agg_mode != "none":
            is_turn_level = self.loss_agg_mode in _TURN_LEVEL_LOSS_AGG_MODES
            for group, start, bs in group_rows:
                if is_turn_level:
                    w_tensor = torch.zeros(
                        group["input_ids"].shape, dtype=torch.float32
                    )
                    for r in range(bs):
                        flat_idx = start + r
                        if not flat_valid[flat_idx]:
                            continue
                        for sp, cw in zip(
                            flat_turn_spans[flat_idx],
                            turn_c_weights[flat_idx],
                            strict=True,
                        ):
                            w_tensor[r, sp] = float(cw)
                    group["user_aware_weight"] = w_tensor
                else:
                    ws = c_weights[start : start + bs]
                    group["user_aware_weight"] = (
                        torch.tensor(ws, dtype=torch.float32)
                        .unsqueeze(1)
                        .expand(group["input_ids"].shape)
                        .clone()
                    )

        stats = self._build_stats(
            by_user_obs=by_user_obs,
            flat_user_ids=flat_user_ids,
            flat_rewards=flat_rewards,
            flat_mean_v=flat_mean_v,
            flat_tokens=flat_tokens,
            flat_total_tokens=flat_total_tokens,
            flat_valid=flat_valid,
            flat_turn_lengths=flat_turn_lengths,
            flat_behavior=flat_behavior,
            has_behavior=has_behavior,
            w_by_user=w_by_user,
            etas_by_user=etas_by_user,
            prev_ema_tokens=prev_ema_tokens,
        )
        self.step += 1
        return stats

    def _build_stats(
        self,
        *,
        by_user_obs: Mapping[int, list[tuple[float, float, int]]],
        flat_user_ids: Sequence[int],
        flat_rewards: Sequence[float],
        flat_mean_v: Sequence[float],
        flat_tokens: Sequence[int],
        flat_total_tokens: Sequence[int],
        flat_valid: Sequence[bool],
        flat_turn_lengths: Sequence[Sequence[int]],
        flat_behavior: Mapping[str, Sequence[float]],
        has_behavior: Mapping[str, bool],
        w_by_user: Mapping[int, float],
        etas_by_user: Mapping[int, list[float]],
        prev_ema_tokens: Mapping[int, float],
    ) -> dict[str, float]:
        toks_by_user: dict[int, int] = defaultdict(int)
        asst_all: dict[int, list[int]] = defaultdict(list)
        asst_win: dict[int, list[int]] = defaultdict(list)
        asst_loss: dict[int, list[int]] = defaultdict(list)
        turns_all: dict[int, list[int]] = defaultdict(list)
        turn_toks_all: dict[int, list[int]] = defaultdict(list)
        tot_all: dict[int, list[int]] = defaultdict(list)
        tot_win: dict[int, list[int]] = defaultdict(list)
        tot_loss: dict[int, list[int]] = defaultdict(list)
        val_bias_by_user: dict[int, list[float]] = defaultdict(list)
        beh_by_user: dict[str, dict[int, list[float]]] = {
            k: defaultdict(list) for k in flat_behavior
        }

        for idx, (uid, rew, mv, tc, tot_c, ok) in enumerate(
            zip(
                flat_user_ids,
                flat_rewards,
                flat_mean_v,
                flat_tokens,
                flat_total_tokens,
                flat_valid,
                strict=True,
            )
        ):
            if not ok:
                continue
            toks_by_user[uid] += tc
            asst_all[uid].append(tc)
            tot_all[uid].append(tot_c)
            if idx < len(flat_turn_lengths) and flat_turn_lengths[idx]:
                tls_i = [int(x) for x in flat_turn_lengths[idx] if int(x) > 0]
                turns_all[uid].append(len(tls_i))
                turn_toks_all[uid].extend(tls_i)
            val_bias_by_user[uid].append(mv - rew)
            if rew >= _SUCCESS_THRESHOLD:
                asst_win[uid].append(tc)
                tot_win[uid].append(tot_c)
            else:
                asst_loss[uid].append(tc)
                tot_loss[uid].append(tot_c)
            for bk in flat_behavior:
                if has_behavior.get(bk):
                    beh_by_user[bk][uid].append(flat_behavior[bk][idx])

        stats: dict[str, float] = {
            "user_memory/global_mean_sr": self.global_mean_sr(),
            "user_memory/step": float(self.step),
        }
        all_uids = sorted(set(self.states.keys()) | set(by_user_obs.keys()))
        for uid in all_uids:
            st = self._ensure_user(uid)
            uname = self.user_name(uid)
            prefix = f"user_memory/{uname}"
            p_long = self.shrunk_long_sr(uid)
            p_short = self.shrunk_short_sr(uid)
            ev = self.explained_variance(uid)
            obs = by_user_obs.get(uid, [])
            m_u = len(obs)
            stats[f"{prefix}/n"] = float(st.n)
            stats[f"{prefix}/long_sr"] = st.long_sr
            stats[f"{prefix}/short_sr"] = st.short_sr
            stats[f"{prefix}/shrunk_long_sr"] = p_long
            stats[f"{prefix}/delta_p"] = p_short - p_long
            stats[f"{prefix}/long_res_var"] = st.long_res_var
            stats[f"{prefix}/long_asst_tokens"] = st.long_asst_tokens
            stats[f"{prefix}/ev"] = ev
            stats[f"{prefix}/score"] = self.user_score(uid)
            stats[f"{prefix}/batch_episodes"] = float(m_u)
            stats[f"{prefix}/batch_tokens"] = float(toks_by_user.get(uid, 0))
            stats[f"{prefix}/w_u"] = float(w_by_user.get(uid, 0.0))
            etas = etas_by_user.get(uid, [])
            stats[f"{prefix}/eta_mean"] = sum(etas) / len(etas) if etas else 1.0
            stats[f"{prefix}/eta_min"] = min(etas) if etas else 1.0
            if m_u > 0:
                batch_sr = sum(r for r, _, _ in obs) / m_u
                batch_mse = sum(e2 for _, e2, _ in obs) / m_u
                batch_var = batch_sr * (1.0 - batch_sr) + self.ev_eps
                stats[f"{prefix}/batch_sr"] = batch_sr
                stats[f"{prefix}/batch_mse"] = batch_mse
                stats[f"{prefix}/batch_ev"] = max(
                    0.0, min(1.0, 1.0 - batch_mse / batch_var)
                )
                vb = val_bias_by_user[uid]
                stats[f"critic/{uname}/val_bias"] = sum(vb) / len(vb)
                stats[f"{prefix}/val_bias"] = sum(vb) / len(vb)
                asst_mean = sum(asst_all[uid]) / len(asst_all[uid])
                stats[f"{prefix}/asst_tokens_mean"] = asst_mean
                if turns_all[uid]:
                    stats[f"{prefix}/turns_mean"] = sum(turns_all[uid]) / len(
                        turns_all[uid]
                    )
                if turn_toks_all[uid]:
                    stats[f"{prefix}/turn_tokens_mean"] = sum(turn_toks_all[uid]) / len(
                        turn_toks_all[uid]
                    )
                    stats[f"{prefix}/turn_tokens_max"] = float(max(turn_toks_all[uid]))
                prev_ema = float(prev_ema_tokens.get(uid, 0.0))
                raw_ratio = (asst_mean / prev_ema) if prev_ema > 0.0 else 1.0
                stats[f"{prefix}/ema_len_ratio"] = raw_ratio
                if self.loss_agg_mode == "user_ema_len":
                    stats[f"{prefix}/ema_len_scale"] = (
                        max(
                            self.ema_len_clip_min,
                            min(self.ema_len_clip_max, raw_ratio),
                        )
                        if prev_ema > 0.0
                        else 1.0
                    )
                stats[f"{prefix}/total_tokens_mean"] = sum(tot_all[uid]) / len(
                    tot_all[uid]
                )
                if asst_win[uid]:
                    w_mean = sum(asst_win[uid]) / len(asst_win[uid])
                    stats[f"{prefix}/asst_tokens_win_mean"] = w_mean
                    stats[f"{prefix}/total_tokens_win_mean"] = sum(tot_win[uid]) / len(
                        tot_win[uid]
                    )
                if asst_loss[uid]:
                    l_mean = sum(asst_loss[uid]) / len(asst_loss[uid])
                    stats[f"{prefix}/asst_tokens_loss_mean"] = l_mean
                    stats[f"{prefix}/total_tokens_loss_mean"] = sum(
                        tot_loss[uid]
                    ) / len(tot_loss[uid])
                if asst_win[uid] and asst_loss[uid]:
                    w_m = sum(asst_win[uid]) / len(asst_win[uid])
                    l_m = sum(asst_loss[uid]) / len(asst_loss[uid])
                    if w_m > 0:
                        stats[f"{prefix}/asst_tokens_loss_win_ratio"] = l_m / w_m
                for bk, metric_name in (
                    ("zero_write", "zero_write_rate"),
                    ("empty_msg", "empty_msg_rate"),
                    ("non_stop", "non_stop_rate"),
                    ("transfer", "transfer_rate"),
                ):
                    vals = beh_by_user[bk].get(uid, [])
                    if vals:
                        stats[f"rollout/{uname}/{metric_name}"] = sum(vals) / len(vals)
        return stats

    def state_dict(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "window_long": self.window_long,
            "window_short": self.window_short,
            "shrink_n0": self.shrink_n0,
            "ev_eps": self.ev_eps,
            "lambda_p": self.lambda_p,
            "weight_delta": self.weight_delta,
            "eta_warmup_steps": self.eta_warmup_steps,
            "loss_agg_mode": self.loss_agg_mode,
            "eta_in_denom": self.eta_in_denom,
            "default_prior_sr": self.default_prior_sr,
        }
        if self.seq_min_tokens != 0:
            cfg["seq_min_tokens"] = self.seq_min_tokens
        if self.turn_min_tokens != 64:
            cfg["turn_min_tokens"] = self.turn_min_tokens
        if self.ema_len_clip_min != 0.5 or self.ema_len_clip_max != 2.0:
            cfg["ema_len_clip_min"] = self.ema_len_clip_min
            cfg["ema_len_clip_max"] = self.ema_len_clip_max
        return {
            "version": 1,
            "user_names": list(self.user_names),
            "step": self.step,
            "config": cfg,
            "states": {
                str(uid): {
                    "long_sr": st.long_sr,
                    "short_sr": st.short_sr,
                    "long_res_var": st.long_res_var,
                    "long_asst_tokens": st.long_asst_tokens,
                    "n": st.n,
                }
                for uid, st in sorted(self.states.items())
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("version") != 1:
            raise ValueError(f"Unsupported OnlineUserMemory state version: {state}")
        if list(state.get("user_names", [])) != self.user_names:
            raise ValueError("Incompatible OnlineUserMemory user_names on recovery")
        expected_cfg = self.state_dict()["config"]
        saved_cfg = state.get("config")
        if saved_cfg != expected_cfg:
            raise ValueError(
                f"Incompatible OnlineUserMemory config on recovery: "
                f"{saved_cfg} != {expected_cfg}"
            )
        self.step = int(state["step"])
        self.states = {}
        for uid_str, raw in state["states"].items():
            self.states[int(uid_str)] = UserMemoryState(
                long_sr=float(raw["long_sr"]),
                short_sr=float(raw["short_sr"]),
                long_res_var=float(raw["long_res_var"]),
                long_asst_tokens=float(raw.get("long_asst_tokens", 0.0)),
                n=int(raw["n"]),
            )

    def load_stats_from_state_dict(self, state: Mapping[str, Any]) -> None:
        """Warm-start per-user statistics from a prior run (e.g., critic-only warmup).

        Unlike ``load_state_dict`` (strict same-run crash recovery), this imports
        calibrated ``(long_sr, short_sr, long_res_var, long_asst_tokens, n)`` across
        different ``loss_agg_mode`` / ``seq_min_tokens`` settings and leaves ``self.step = 0``.
        """
        if state.get("version") != 1:
            raise ValueError(f"Unsupported OnlineUserMemory state version: {state}")
        if list(state.get("user_names", [])) != self.user_names:
            raise ValueError(
                "Incompatible OnlineUserMemory user_names on warm-start init: "
                f"{state.get('user_names')} != {self.user_names}"
            )
        raw_states = state.get("states")
        if not isinstance(raw_states, Mapping) or not raw_states:
            raise ValueError("Warm-start OnlineUserMemory state has no user states")
        loaded: dict[int, UserMemoryState] = {}
        for uid_str, raw in raw_states.items():
            loaded[int(uid_str)] = UserMemoryState(
                long_sr=float(raw["long_sr"]),
                short_sr=float(raw["short_sr"]),
                long_res_var=float(raw["long_res_var"]),
                long_asst_tokens=float(raw.get("long_asst_tokens", 0.0)),
                n=int(raw["n"]),
            )
        self.states = loaded

    def save_state_file(self, path: str | Path) -> Path:
        """Atomically persist OnlineUserMemory state to a standalone JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state_dict(), indent=2, sort_keys=True) + "\n")
        tmp.replace(out)
        return out


def load_user_memory_init_file(path: str | Path) -> dict[str, Any]:
    """Load an OnlineUserMemory state dict from either user_memory_state.json or trainer_state.json."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"user_memory_init_path not found: {p}")
    data = json.loads(p.read_text())
    if (
        isinstance(data, Mapping)
        and "user_memory" in data
        and isinstance(data["user_memory"], Mapping)
    ):
        return dict(data["user_memory"])
    if isinstance(data, Mapping) and "version" in data and "states" in data:
        return dict(data)
    raise ValueError(f"Unrecognized user_memory state format in {p}")


_TAU2_NON_WRITE_TOOLS = frozenset(
    {
        "calculate",
        "think",
        "transfer_to_human_agents",
        "find_user_id_by_email",
        "find_user_id_by_name_zip",
        "get_flight_status",
        "get_item_details",
        "get_order_details",
        "get_product_details",
        "get_reservation_details",
        "get_user_details",
        "list_all_airports",
        "list_all_product_types",
        "search_direct_flight",
        "search_onestop_flight",
    }
)
_TAU2_NON_STOP_REASONS = frozenset(
    {"timeout", "max_steps", "context_limit", "too_many_errors"}
)


def episode_behavior_flags(
    messages: Sequence[Any], stop_reason: str | None
) -> dict[str, int]:
    """Compute lightweight 0/1 behavioral flags directly from completed episode messages."""
    has_write = False
    has_empty_msg = False
    has_transfer = False
    for msg in messages:
        role = getattr(msg, "role", None)
        if role is None and isinstance(msg, Mapping):
            role = msg.get("role")
        if role != "assistant":
            continue
        content = getattr(msg, "content", None)
        if content is None and isinstance(msg, Mapping):
            content = msg.get("content")
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls is None and isinstance(msg, Mapping):
            tool_calls = msg.get("tool_calls")
        tool_calls = tool_calls or []
        if not (isinstance(content, str) and content.strip()) and not tool_calls:
            has_empty_msg = True
        for tc in tool_calls:
            name = getattr(tc, "name", None)
            if name is None and isinstance(tc, Mapping):
                fn = tc.get("function")
                name = fn.get("name") if isinstance(fn, Mapping) else tc.get("name")
            if not name:
                continue
            if name == "transfer_to_human_agents":
                has_transfer = True
            elif name not in _TAU2_NON_WRITE_TOOLS and not str(name).startswith(
                ("get_", "find_", "list_", "search_")
            ):
                has_write = True
    return {
        "ep_zero_write": 0 if has_write else 1,
        "ep_empty_msg": 1 if has_empty_msg else 0,
        "ep_non_stop": 1 if (stop_reason in _TAU2_NON_STOP_REASONS) else 0,
        "ep_transfer": 1 if has_transfer else 0,
    }
