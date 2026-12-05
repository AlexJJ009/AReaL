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

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch

from areal.infra.rpc.rtensor import RTensor

VALID_USER_SAMPLING_MODES = frozenset({"stratified", "random", "group_mixed"})
VALID_USER_LOSS_AGG_MODES = frozenset(
    {
        "none",
        "user_bal",
        "user_seq",
        "user_weight",
        "user_high_sr",
        "user_dro",
        "traj_huber",
        "both",
    }
)
_SUCCESS_THRESHOLD = 1.0 - 1e-6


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
    """Compact RL-native state per user: 3 floats + 1 int."""

    long_sr: float = 0.0
    short_sr: float = 0.0
    long_res_var: float = 0.0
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
        self, uid: int, rewards: Sequence[float], residuals_sq: Sequence[float]
    ) -> None:
        """Update one user's dual-timescale memory with async count-scaled EMA."""
        m = len(rewards)
        if m == 0:
            return
        if len(residuals_sq) != m:
            raise ValueError("rewards and residuals_sq length mismatch")
        st = self._ensure_user(uid)
        batch_sr = sum(rewards) / m
        batch_res_var = sum(residuals_sq) / m
        if st.n == 0:
            st.long_sr = batch_sr
            st.short_sr = batch_sr
            st.long_res_var = batch_res_var
            st.n = m
            return
        alpha_l = 1.0 - math.exp(-m / self.window_long)
        alpha_s = 1.0 - math.exp(-m / self.window_short)
        st.long_sr = (1.0 - alpha_l) * st.long_sr + alpha_l * batch_sr
        st.short_sr = (1.0 - alpha_s) * st.short_sr + alpha_s * batch_sr
        st.long_res_var = (1.0 - alpha_l) * st.long_res_var + alpha_l * batch_res_var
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
    ) -> list[RTensor]:
        """Prepend tokenized user-memory prefix to each group's critic prefix transport.

        If ``critic_user_scenario`` already populated ``critic_prefix_input_ids``,
        the memory block is prepended ahead of the scenario block so both switches
        compose cleanly for 2x2 ablations. Returns any superseded ``RTensor`` handles
        so the caller can free remote worker shards without leaking storage.
        """
        prefix_cache: dict[int, list[int]] = {}
        superseded: list[RTensor] = []
        for group in groups:
            uids = (
                RTensor.localize(group["user_id"]).tolist()
                if "user_id" in group
                else [0] * int(group["input_ids"].shape[0])
            )
            mem_seqs: list[list[int]] = []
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
                mem_seqs.append(prefix_cache[uid_int])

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

    def compute_weights(
        self,
        *,
        user_ids: Sequence[int],
        rewards: Sequence[float],
        residuals: Sequence[float],
        token_counts: Sequence[int],
        is_valid: Sequence[bool],
    ) -> tuple[list[float], dict[int, float], dict[int, list[float]]]:
        """Compute exact post-adv_norm actor weights c_i for the global batch.

        Returns ``(c_weights, w_by_user, etas_by_user)``.
        With ``loss_reduction='token_mean'``, AReaL divides by ``N_total``.
        Setting ``c_i = w_u * eta_i * (N_total / D_u)`` makes ``N_total`` cancel
        exactly across all FSDP DP ranks and FFD-packed microbatches.
        """
        n_items = len(user_ids)
        c_weights = [0.0] * n_items

        by_user: dict[int, list[int]] = defaultdict(list)
        n_total = 0
        for i in range(n_items):
            if not is_valid[i] or token_counts[i] <= 0:
                continue
            by_user[int(user_ids[i])].append(i)
            n_total += int(token_counts[i])

        present_users = sorted(by_user.keys())
        if not present_users or n_total <= 0:
            return c_weights, {}, {}

        if self.loss_agg_mode == "none":
            for u in present_users:
                for i in by_user[u]:
                    c_weights[i] = 1.0
            w_by_user = {
                u: sum(token_counts[i] for i in by_user[u]) / n_total
                for u in present_users
            }
            etas_by_user = {u: [1.0] * len(by_user[u]) for u in present_users}
            return c_weights, w_by_user, etas_by_user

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

        # 3. Combine into global-denominator actor multiplier c_i.
        for u in present_users:
            idxs = by_user[u]
            w_u = w_by_user[u]
            if self.loss_agg_mode == "user_seq":
                m_u = len(idxs)
                for i in idxs:
                    c_weights[i] = w_u * (1.0 / m_u) * (n_total / token_counts[i])
            else:
                if self.eta_in_denom:
                    d_u = sum(eta_by_idx[i] * token_counts[i] for i in idxs)
                else:
                    d_u = float(sum(token_counts[i] for i in idxs))
                if d_u <= 0:
                    continue
                for i in idxs:
                    c_weights[i] = w_u * eta_by_idx[i] * (n_total / d_u)

        return c_weights, w_by_user, etas_by_user

    def process_batch(
        self, groups: list[dict[str, torch.Tensor | RTensor]]
    ) -> dict[str, float]:
        """Observe fresh critic values, update OnlineUserMemory, and attach actor weights."""
        flat_user_ids: list[int] = []
        flat_rewards: list[float] = []
        flat_residuals: list[float] = []
        flat_tokens: list[int] = []
        flat_valid: list[bool] = []
        group_rows: list[tuple[dict[str, Any], int, int]] = []

        by_user_obs: dict[int, list[tuple[float, float]]] = defaultdict(list)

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
                        flat_residuals.append(0.0)
                        flat_tokens.append(0)
                        flat_valid.append(False)
                    continue
            else:
                is_pad = [False] * bs

            keys = ["rewards", "loss_mask"]
            if "values" in group:
                keys.append("values")
            if "user_id" in group:
                keys.append("user_id")
            local = RTensor.localize({k: group[k] for k in keys})

            # Align with PPOActor._compute_advantages: loss_mask is rolled left by 1
            # so position t marks the token whose value estimate is values[:, t].
            rolled_mask = torch.roll(local["loss_mask"].float(), shifts=-1, dims=-1)
            tok_counts = rolled_mask.sum(-1)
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

            for r in range(bs):
                uid = int(uids_t[r].item())
                rew = float(rewards_t[r].item())
                tc = int(round(float(tok_counts[r].item())))
                res = rew - float(mean_v[r].item())
                valid = (not is_pad[r]) and (tc > 0)
                flat_user_ids.append(uid)
                flat_rewards.append(rew)
                flat_residuals.append(res)
                flat_tokens.append(tc)
                flat_valid.append(valid)
                if valid:
                    by_user_obs[uid].append((rew, res * res))

        # Update online memory with step k observations (detached rewards & values).
        for uid, obs in by_user_obs.items():
            self.update_user(
                uid,
                [r for r, _ in obs],
                [e2 for _, e2 in obs],
            )

        c_weights, w_by_user, etas_by_user = self.compute_weights(
            user_ids=flat_user_ids,
            rewards=flat_rewards,
            residuals=flat_residuals,
            token_counts=flat_tokens,
            is_valid=flat_valid,
        )

        # Attach actor-only weights only when loss aggregation is active.
        if self.loss_agg_mode != "none":
            for group, start, bs in group_rows:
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
            flat_tokens=flat_tokens,
            flat_valid=flat_valid,
            w_by_user=w_by_user,
            etas_by_user=etas_by_user,
        )
        self.step += 1
        return stats

    def _build_stats(
        self,
        *,
        by_user_obs: Mapping[int, list[tuple[float, float]]],
        flat_user_ids: Sequence[int],
        flat_tokens: Sequence[int],
        flat_valid: Sequence[bool],
        w_by_user: Mapping[int, float],
        etas_by_user: Mapping[int, list[float]],
    ) -> dict[str, float]:
        toks_by_user: dict[int, int] = defaultdict(int)
        for uid, tc, ok in zip(flat_user_ids, flat_tokens, flat_valid, strict=True):
            if ok:
                toks_by_user[uid] += tc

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
            stats[f"{prefix}/ev"] = ev
            stats[f"{prefix}/score"] = self.user_score(uid)
            stats[f"{prefix}/batch_episodes"] = float(m_u)
            stats[f"{prefix}/batch_tokens"] = float(toks_by_user.get(uid, 0))
            stats[f"{prefix}/w_u"] = float(w_by_user.get(uid, 0.0))
            etas = etas_by_user.get(uid, [])
            stats[f"{prefix}/eta_mean"] = sum(etas) / len(etas) if etas else 1.0
            stats[f"{prefix}/eta_min"] = min(etas) if etas else 1.0
            if m_u > 0:
                batch_sr = sum(r for r, _ in obs) / m_u
                batch_mse = sum(e2 for _, e2 in obs) / m_u
                batch_var = batch_sr * (1.0 - batch_sr) + self.ev_eps
                stats[f"{prefix}/batch_sr"] = batch_sr
                stats[f"{prefix}/batch_mse"] = batch_mse
                stats[f"{prefix}/batch_ev"] = max(
                    0.0, min(1.0, 1.0 - batch_mse / batch_var)
                )
        return stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "user_names": list(self.user_names),
            "step": self.step,
            "config": {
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
            },
            "states": {
                str(uid): {
                    "long_sr": st.long_sr,
                    "short_sr": st.short_sr,
                    "long_res_var": st.long_res_var,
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
                n=int(raw["n"]),
            )
