"""Semantically-Anchored VQ-Radio (32 discrete tactical codes: 24 grounded + 8 emergent).

Provides:
- ``RADIO_VOCAB`` (24 grounded tactical callouts + 8 emergent slots E0..E7)
- ``RADIO_SUMMARY_DIM`` / ``RADIO_SUMMARY_NAMES`` (10-bit sender-local honest radio summary)
- ``decode_radio_code`` / ``build_radio_anchor_embeddings`` / ``infer_grounding_targets``
- ``extract_heard_teammate_summary_targets`` / ``extract_heard_codebag_targets``
- ``shuffle_alive_radio_embeddings`` / ``compute_rx_bias_reg``
- ``RadioBusState`` & ``RadioChannel`` (strict Honest-View 1-tick causal delay, blackout,
  proximity range clipping, alive/team/no-self-hearing masks)
- ``SemanticallyAnchoredVQRadio`` (STE vector quantization + permutation-invariant NaN-safe
  masked cross-attention receiver with zero-init residual + VQ/semantic/entropy/grounding
  losses + dead-code revival)
- ``RadioSemanticAnchorProjector`` (training-only 16 -> 1024 projection)
- ``RadioRxAuxHeads`` (training-only scale-invariant weight-normalized receiver probes)
"""

from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.contract import (
    RULE_COMMS_BLACKOUT,
    RULE_PROXIMITY_RADIO,
    SO_BLIND,
    SO_HEALING,
    SO_NEARBY_DROP,
    SO_RELOAD_FRAC,
    SO_SHIELD_UP,
    SO_UTIL_KIND,
)

_C_LINEAR = torch._C._nn.linear
_C_LAYER_NORM = torch.layer_norm

VQ_NUM_GROUNDED = 24
VQ_NUM_EMERGENT = 8
VQ_NUM_CODES = 32
VQ_CODE_DIM = 16
VQ_OUT_DIM = 24
VQ_TEXT_DIM = 1024

RADIO_SUMMARY_DIM = 10
RADIO_SUMMARY_NAMES: tuple[str, ...] = (
    "contact",
    "multiple",
    "blinded",
    "suppressed",
    "reloading",
    "need_heal",
    "healing",
    "shield_up",
    "obj_active",
    "util_used",
)
assert len(RADIO_SUMMARY_NAMES) == RADIO_SUMMARY_DIM

DEFAULT_RADIO_RANGE = 14.0

RADIO_VOCAB: tuple[dict[str, Any], ...] = (
    {
        "id": 0,
        "tag": "HOLD",
        "category": "move",
        "emergent": False,
        "description": "Hold current tactical position and watch angle patiently.",
    },
    {
        "id": 1,
        "tag": "CONTACT",
        "category": "combat",
        "emergent": False,
        "description": "Single hostile enemy spotted in direct line of sight.",
    },
    {
        "id": 2,
        "tag": "MULTIPLE",
        "category": "combat",
        "emergent": False,
        "description": "Multiple enemies spotted pushing together on this lane.",
    },
    {
        "id": 3,
        "tag": "CLEAR",
        "category": "move",
        "emergent": False,
        "description": "Sector and sightlines are clear of enemy threats.",
    },
    {
        "id": 4,
        "tag": "PUSHING",
        "category": "move",
        "emergent": False,
        "description": "Advancing aggressively forward to take map control.",
    },
    {
        "id": 5,
        "tag": "FALL BACK",
        "category": "move",
        "emergent": False,
        "description": "Disengaging and retreating to safer defensive cover.",
    },
    {
        "id": 6,
        "tag": "FLANK A",
        "category": "move",
        "emergent": False,
        "description": "Flanking wide around to pressure Site A from the side.",
    },
    {
        "id": 7,
        "tag": "FLANK B",
        "category": "move",
        "emergent": False,
        "description": "Flanking wide around to pressure Site B from the side.",
    },
    {
        "id": 8,
        "tag": "ROTATE A",
        "category": "move",
        "emergent": False,
        "description": "Rotating squad toward Site A to reinforce or execute.",
    },
    {
        "id": 9,
        "tag": "ROTATE B",
        "category": "move",
        "emergent": False,
        "description": "Rotating squad toward Site B to reinforce or execute.",
    },
    {
        "id": 10,
        "tag": "BREACHING",
        "category": "combat",
        "emergent": False,
        "description": "Breaching door or choke point to force entry onto site.",
    },
    {
        "id": 11,
        "tag": "SHIELD UP",
        "category": "combat",
        "emergent": False,
        "description": "Breacher ballistic shield raised to absorb frontal fire.",
    },
    {
        "id": 12,
        "tag": "FLASH OUT",
        "category": "utility",
        "emergent": False,
        "description": "Throwing flashbang grenade ahead, avert friendly sightlines.",
    },
    {
        "id": 13,
        "tag": "BLINDED!",
        "category": "utility",
        "emergent": False,
        "description": "Blinded by flashbang explosion and temporarily unable to see.",
    },
    {
        "id": 14,
        "tag": "SMOKE OUT",
        "category": "utility",
        "emergent": False,
        "description": "Deploying smoke screen to cut enemy line of sight.",
    },
    {
        "id": 15,
        "tag": "SUPPRESSED",
        "category": "combat",
        "emergent": False,
        "description": "Pinned down under heavy hostile suppressing fire.",
    },
    {
        "id": 16,
        "tag": "PINNING",
        "category": "combat",
        "emergent": False,
        "description": "Laying down suppressing fire to pin enemy behind cover.",
    },
    {
        "id": 17,
        "tag": "RELOADING",
        "category": "combat",
        "emergent": False,
        "description": "Reloading weapon magazine and temporarily unable to shoot.",
    },
    {
        "id": 18,
        "tag": "NEED HEAL",
        "category": "medical",
        "emergent": False,
        "description": "Critically low health and requesting buddy field medical heal.",
    },
    {
        "id": 19,
        "tag": "HEALING",
        "category": "medical",
        "emergent": False,
        "description": "Applying field medkit to restore wounded teammate health.",
    },
    {
        "id": 20,
        "tag": "PLANTING",
        "category": "move",
        "emergent": False,
        "description": "Arming objective charge on target site, need cover.",
    },
    {
        "id": 21,
        "tag": "DEFUSING",
        "category": "move",
        "emergent": False,
        "description": "Defusing armed objective on site, cover me.",
    },
    {
        "id": 22,
        "tag": "CROSSFIRE",
        "category": "combat",
        "emergent": False,
        "description": "Setting up intersecting crossfire angles with teammate.",
    },
    {
        "id": 23,
        "tag": "SCAVENGE",
        "category": "utility",
        "emergent": False,
        "description": "Low on ammo and scavenging a nearby dropped weapon.",
    },
    *(
        {
            "id": 24 + i,
            "tag": f"E{i}",
            "category": "emergent",
            "emergent": True,
            "description": f"Emergent learned tactical radio signal slot E{i}.",
        }
        for i in range(VQ_NUM_EMERGENT)
    ),
)

assert len(RADIO_VOCAB) == VQ_NUM_CODES


def decode_radio_code(code_id: int) -> dict[str, Any]:
    """Decode an integer radio code ID ``0..31`` into its vocabulary metadata dict."""
    idx = int(code_id)
    if idx < 0 or idx >= VQ_NUM_CODES:
        raise ValueError(f"Radio code_id out of range [0, {VQ_NUM_CODES - 1}]: {idx}")
    return dict(RADIO_VOCAB[idx])


def _sha256_unit_gaussian(key: str, dim: int) -> torch.Tensor:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vec = torch.randn((dim,), generator=gen, dtype=torch.float32)
    return F.normalize(vec, dim=0, eps=1e-8)


def _hash_radio_anchor_embeddings() -> torch.Tensor:
    rows = [
        _sha256_unit_gaussian(
            f"vq_radio_v1|{entry['id']}|{entry['tag']}|{entry['category']}|{entry['description']}",
            VQ_TEXT_DIM,
        )
        for entry in RADIO_VOCAB[:VQ_NUM_GROUNDED]
    ]
    return torch.stack(rows, dim=0)


def _fetch_ollama_embeddings(
    texts: list[str],
    model: str = "qwen3-embedding:0.6b-q8_0",
    base_url: str = "http://127.0.0.1:11434",
    timeout_s: float = 30.0,
    keep_alive: str = "0s",
) -> torch.Tensor:
    url = base_url.rstrip("/") + "/api/embed"
    payload = json.dumps({"model": model, "input": texts, "keep_alive": keep_alive}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    embs = raw.get("embeddings")
    if not isinstance(embs, list) or len(embs) != len(texts):
        raise RuntimeError(f"Unexpected Ollama /api/embed response: keys={list(raw.keys())}")
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise RuntimeError(f"Unexpected Ollama embedding shape: {arr.shape}")
    if not np.isfinite(arr).all():
        raise RuntimeError("Non-finite Ollama embedding")
    if arr.shape[1] != VQ_TEXT_DIM:
        # Deterministically adapt dimension if a custom Ollama model has non-1024 width.
        gen = torch.Generator(device="cpu").manual_seed(1337)
        proj = torch.randn((arr.shape[1], VQ_TEXT_DIM), generator=gen, dtype=torch.float32) / math.sqrt(arr.shape[1])
        t = torch.from_numpy(arr) @ proj
    else:
        t = torch.from_numpy(arr)
    out = F.normalize(t, dim=-1, eps=1e-8)
    if not torch.isfinite(out).all():
        raise RuntimeError("Non-finite normalized Ollama embedding")
    return out


RADIO_ANCHOR_CACHE_ENV = "TACTISWARM_RADIO_CACHE_DIR"


def resolve_radio_anchor_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """Resolve persistent VQ-Radio anchor cache directory.

    Precedence: explicit ``cache_dir`` > ``$TACTISWARM_RADIO_CACHE_DIR`` > ``~/.cache/tactiswarm``.
    """
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir)
    env_dir = os.environ.get(RADIO_ANCHOR_CACHE_ENV, "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "tactiswarm"


def build_radio_anchor_embeddings(
    backend: str = "hash",
    cache_dir: Path | str | None = None,
    model: str = "qwen3-embedding:0.6b-q8_0",
    return_backend: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, str]:
    """Build ``(24, 1024)`` L2-normalized float32 anchor embeddings for grounded radio codes.

    Args:
        backend: ``"hash"`` (deterministic SHA-256 unit-Gaussian prototypes, zero network),
            ``"ollama"`` (calls ``http://127.0.0.1:11434/api/embed`` with atomic
            ``.npy`` cache), or ``"auto"`` (tries Ollama then falls back to ``"hash"``).
        cache_dir: Directory for atomic ``.npy`` caching of Ollama embeddings. Defaults to
            ``$TACTISWARM_RADIO_CACHE_DIR`` or ``~/.cache/tactiswarm`` so repeated runs
            across worktrees never re-hit Ollama.
        model: Ollama embedding model identifier.
        return_backend: When True, return ``(embeddings, used_backend)`` where
            ``used_backend`` is ``"ollama"`` or ``"hash"``.
    """
    backend_l = backend.lower().strip()
    if backend_l == "hash":
        embs = _hash_radio_anchor_embeddings()
        return (embs, "hash") if return_backend else embs

    if backend_l not in ("ollama", "auto"):
        raise ValueError(f"Unknown anchor embedding backend: {backend!r} (expected 'hash', 'ollama', or 'auto')")

    descriptions = [f"{e['tag']}: {e['description']}" for e in RADIO_VOCAB[:VQ_NUM_GROUNDED]]
    cdir = resolve_radio_anchor_cache_dir(cache_dir)
    sig = hashlib.sha256(f"{model}|{'||'.join(descriptions)}".encode("utf-8")).hexdigest()[:12]
    safe_model = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in model)
    cache_path = cdir / f"vq_radio_anchors_{safe_model}_{sig}.npy"
    if cache_path.is_file():
        try:
            cached = np.load(cache_path, allow_pickle=False)
            if cached.shape == (VQ_NUM_GROUNDED, VQ_TEXT_DIM) and bool(np.isfinite(cached).all()):
                t_np = np.asarray(cached, dtype=np.float32)
                if bool(np.isfinite(t_np).all()):
                    out = F.normalize(torch.from_numpy(t_np), dim=-1, eps=1e-8)
                    if bool(torch.isfinite(out).all()):
                        return (out, "ollama") if return_backend else out
        except Exception:
            pass

    try:
        embs = _fetch_ollama_embeddings(descriptions, model=model)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_path.parent,
                prefix=f"{cache_path.stem}.",
                suffix=".tmp.npy",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                np.save(tmp_file, embs.cpu().numpy())
            os.replace(tmp_path, cache_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return (embs, "ollama") if return_backend else embs
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        if backend_l == "auto":
            embs = _hash_radio_anchor_embeddings()
            return (embs, "hash") if return_backend else embs
        raise RuntimeError(f"Failed to fetch Ollama radio anchor embeddings for model {model!r}: {exc}") from exc


def infer_grounding_targets(
    self_obs: torch.Tensor,
    tokens: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer weak grounded radio targets strictly from honest ``self_obs`` (50 dims) and optional tokens.

    Verified against ``observe_env`` in ``sim/tactiswarm_core.c``:
        [2..3] vx*0.1, vy*0.1 | [6] hp/max_hp | [8] alive | [9] team (0=Blue,1=Red)
        [14] fire_cd/max_fire_cd | [17..18] site_a rel (dx,dy)/map_w | [19] site_a_prog
        [20..21] site_b rel (dx,dy)/map_w | [22] site_b_prog | [23] armed_A | [24] armed_B
        [25] defuse_prog | [30] in_site (+1=A,-1=B,0=none) | [31] last_act*0.25
        [32] ammo/max_ammo | [33] reload_cd/max_reload | [35] suppression | [36] crouched
        [37] vaulting | [40] blind_norm | [42] healing_target>=0 | [46] util_kind (+1=flash,0=smoke,-1=HE)
        [47] nearby_drop | [49] shield_up
        tokens[..., 1] > 0.5: TS_TOK_ENEMY_VIS | tokens[..., 2] > 0.5: TS_TOK_ENEMY_MEM

    Returns:
        ``(target_ids, has_target)`` with shapes ``(*lead,)`` long and bool.
    """
    lead_shape = self_obs.shape[:-1]
    device = self_obs.device

    vx = self_obs[..., 2]
    vy = self_obs[..., 3]
    speed_sq = vx.pow(2) + vy.pow(2)
    hp_norm = self_obs[..., 6]
    alive = self_obs[..., 8] > 0.5
    team_defend = self_obs[..., 9] > 0.5
    fire_cd_norm = self_obs[..., 14]
    site_a_dx = self_obs[..., 17]
    site_a_dy = self_obs[..., 18]
    site_a_prog = self_obs[..., 19]
    site_b_dx = self_obs[..., 20]
    site_b_dy = self_obs[..., 21]
    site_b_prog = self_obs[..., 22]
    armed_a = self_obs[..., 23] > 0.5
    armed_b = self_obs[..., 24] > 0.5
    defuse_prog = self_obs[..., 25]
    in_site_a = self_obs[..., 30] > 0.5
    in_site_b = self_obs[..., 30] < -0.5
    last_act = self_obs[..., 31]
    ammo_norm = self_obs[..., 32]
    reloading = self_obs[..., SO_RELOAD_FRAC] > 0.05
    suppressed = self_obs[..., 35] >= 0.40
    crouched = self_obs[..., 36] > 0.5
    vaulting = self_obs[..., 37] > 0.5
    blinded = self_obs[..., SO_BLIND] > 0.05
    healing = self_obs[..., SO_HEALING] > 0.5
    util_kind = self_obs[..., SO_UTIL_KIND]
    nearby_drop = self_obs[..., SO_NEARBY_DROP] > 0.5
    shield_up = self_obs[..., SO_SHIELD_UP] > 0.5

    # Lower-priority honest-view rules from self_obs alone
    speed = speed_sq.clamp_min(1e-12).sqrt()
    dist_a = (site_a_dx.pow(2) + site_a_dy.pow(2)).clamp_min(1e-12).sqrt()
    dist_b = (site_b_dx.pow(2) + site_b_dy.pow(2)).clamp_min(1e-12).sqrt()
    cos_a = (vx * site_a_dx + vy * site_a_dy) / (speed * dist_a)
    cos_b = (vx * site_b_dx + vy * site_b_dy) / (speed * dist_b)
    outside_sites = (~in_site_a) & (~in_site_b)
    align_a = outside_sites & (speed_sq >= 0.16) & (dist_a > 0.15) & (cos_a > 0.85)
    align_b = outside_sites & (speed_sq >= 0.16) & (dist_b > 0.15) & (cos_b > 0.85)
    prefer_b = (armed_b & (~armed_a)) | ((armed_a == armed_b) & (dist_b < dist_a))
    rotate_a = align_a & ((~align_b) | (~prefer_b))
    rotate_b = align_b & ((~align_a) | prefer_b)

    fall_back = (hp_norm > 0.0) & (hp_norm <= 0.45) & (speed_sq >= 0.12)
    breaching = vaulting
    pinning = (fire_cd_norm > 0.5) & (ammo_norm > 0.1)

    used_util = (last_act >= 0.70) & (last_act <= 0.80)
    defusing = team_defend & (defuse_prog > 0.01) & ((armed_a & in_site_a) | (armed_b & in_site_b))
    planting = (~team_defend) & (
        (in_site_a & (site_a_prog > 0.01) & (~armed_a))
        | (in_site_b & (site_b_prog > 0.01) & (~armed_b))
    )
    need_heal = (hp_norm > 0.0) & (hp_norm <= 0.35)
    scavenge = nearby_drop & (ammo_norm <= 0.25)
    flash_out = (util_kind > 0.5) & used_util
    smoke_out = (util_kind.abs() <= 0.5) & used_util
    holding = crouched & (speed_sq < 0.01)

    target_ids = torch.zeros(lead_shape, device=device, dtype=torch.long)
    has_target = torch.zeros(lead_shape, device=device, dtype=torch.bool)

    clear_site: torch.Tensor | None = None
    contact_single: torch.Tensor | None = None
    contact_multiple: torch.Tensor | None = None
    if tokens is not None and token_mask is not None:
        tok_d = tokens.to(device=device)
        tm_raw = token_mask.to(device=device)
        tm_valid = tm_raw if tm_raw.dtype == torch.bool else (tm_raw > 0)
        n_vis_enemies = ((tok_d[..., 1] > 0.5) & tm_valid).sum(dim=-1)
        n_mem_enemies = ((tok_d[..., 2] > 0.5) & tm_valid).sum(dim=-1)
        clear_site = (
            (n_vis_enemies == 0)
            & (n_mem_enemies == 0)
            & (in_site_a | in_site_b)
            & (~suppressed)
            & (~blinded)
        )
        contact_single = n_vis_enemies == 1
        contact_multiple = n_vis_enemies >= 2

    # Apply strictly from lowest priority to highest priority so enemy contact & urgent
    # tactical events override passive crouch/hold/rotation, while neutral transit stays
    # unlabeled for emergent codes E0..E7.
    rules_list: list[tuple[torch.Tensor, int]] = []
    if clear_site is not None:
        rules_list.append((clear_site, 3))        # CLEAR
    rules_list.extend(
        [
            (rotate_a, 8),                        # ROTATE A
            (rotate_b, 9),                        # ROTATE B
            (holding, 0),                         # HOLD
            (fall_back, 5),                       # FALL BACK
            (breaching, 10),                      # BREACHING
            (pinning, 16),                        # PINNING
            (scavenge, 23),                       # SCAVENGE
            (need_heal, 18),                      # NEED HEAL
            (suppressed, 15),                     # SUPPRESSED
        ]
    )
    if contact_single is not None and contact_multiple is not None:
        rules_list.append((contact_single, 1))    # CONTACT
        rules_list.append((contact_multiple, 2))  # MULTIPLE
    rules_list.extend(
        [
            (smoke_out, 14),                      # SMOKE OUT
            (flash_out, 12),                      # FLASH OUT
            (shield_up, 11),                      # SHIELD UP
            (reloading, 17),                      # RELOADING
            (planting, 20),                       # PLANTING
            (defusing, 21),                       # DEFUSING
            (healing, 19),                        # HEALING
            (blinded, 13),                        # BLINDED!
        ]
    )

    for cond, code_id in rules_list:
        m = alive & cond
        target_ids = torch.where(m, torch.full_like(target_ids, code_id), target_ids)
        has_target = has_target | m

    return target_ids, has_target


def extract_heard_teammate_summary_targets(
    self_obs: torch.Tensor,
    tokens: torch.Tensor | None,
    token_mask: torch.Tensor | None,
    radio_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract 10-bit binary-any honest summary targets of tick ``t-1`` senders heard at tick ``t``.

    Args:
        self_obs: ``(T, N, A, >=50)`` tensor of honest agent self-observations.
        tokens: Optional ``(T, N, A, K, 16)`` entity token tensor.
        token_mask: Optional ``(T, N, A, K)`` entity token validity mask.
        radio_mask: ``(T, N, A, A)`` causal 1-tick mask at tick ``t`` referencing tick ``t-1`` senders.

    Returns:
        ``(targets, valid_mask)`` with shapes ``(T-1, N, A, 10)`` float32 in ``{0, 1}``
        and ``(T-1, N, A)`` bool (strictly enforcing blackout and proximity via ``radio_mask``).
    """
    t_len, n_envs, n_agents = self_obs.shape[:3]
    device = self_obs.device
    if t_len < 2:
        return (
            torch.zeros((0, n_envs, n_agents, RADIO_SUMMARY_DIM), device=device, dtype=torch.float32),
            torch.zeros((0, n_envs, n_agents), device=device, dtype=torch.bool),
        )

    so = self_obs[:-1]  # tick t-1 senders: (T-1, N, A, D)
    if tokens is not None and token_mask is not None:
        tok_prev = tokens[:-1].to(device=device)
        tm_raw = token_mask[:-1].to(device=device)
        tm_prev = tm_raw if tm_raw.dtype == torch.bool else (tm_raw > 0)
        n_vis = ((tok_prev[..., 1] > 0.5) & tm_prev).sum(dim=-1)
        f_contact = n_vis >= 1
        f_multiple = n_vis >= 2
    else:
        f_contact = torch.zeros((t_len - 1, n_envs, n_agents), device=device, dtype=torch.bool)
        f_multiple = torch.zeros((t_len - 1, n_envs, n_agents), device=device, dtype=torch.bool)

    blinded = so[..., 40] > 0.05
    suppressed = so[..., 35] >= 0.40
    reloading = so[..., 33] > 0.05
    need_heal = (so[..., 6] > 0.0) & (so[..., 6] <= 0.35)
    healing = so[..., 42] > 0.5
    shield_up = so[..., 49] > 0.5

    team_defend = so[..., 9] > 0.5
    site_a_prog = so[..., 19]
    site_b_prog = so[..., 22]
    armed_a = so[..., 23] > 0.5
    armed_b = so[..., 24] > 0.5
    defuse_prog = so[..., 25]
    in_site_a = so[..., 30] > 0.5
    in_site_b = so[..., 30] < -0.5
    defusing = team_defend & (defuse_prog > 0.01) & ((armed_a & in_site_a) | (armed_b & in_site_b))
    planting = (~team_defend) & (
        (in_site_a & (site_a_prog > 0.01) & (~armed_a))
        | (in_site_b & (site_b_prog > 0.01) & (~armed_b))
    )
    obj_active = planting | defusing
    util_used = (so[..., 31] >= 0.70) & (so[..., 31] <= 0.80)

    prev_feats = torch.stack(
        (
            f_contact,
            f_multiple,
            blinded,
            suppressed,
            reloading,
            need_heal,
            healing,
            shield_up,
            obj_active,
            util_used,
        ),
        dim=-1,
    ).to(dtype=torch.float32)  # (T-1, N, A, 10)

    mask_raw = radio_mask[1:].to(device=device)
    mask_b = mask_raw if mask_raw.dtype == torch.bool else (mask_raw > 0.5)
    mask_f = mask_b.to(dtype=torch.float32)  # (T-1, N, A, A)

    targets = (torch.matmul(mask_f, prev_feats) > 0.5).to(torch.float32)
    valid_mask = mask_b.any(dim=-1) & (self_obs[1:, ..., 8] > 0.5)
    return targets, valid_mask


def extract_heard_codebag_targets(
    code_ids: torch.Tensor,
    radio_mask: torch.Tensor,
    num_codes: int = VQ_NUM_CODES,
) -> torch.Tensor:
    """Compute multi-hot ``(T-1, N, A, num_codes)`` float32 codebag of tick ``t-1`` senders heard via ``radio_mask[1:]``."""
    t_len, n_envs, n_agents = code_ids.shape[:3]
    device = code_ids.device
    if t_len < 2:
        return torch.zeros((0, n_envs, n_agents, num_codes), device=device, dtype=torch.float32)

    prev_ids = code_ids[:-1].to(device=device, dtype=torch.long).clamp(0, num_codes - 1)
    prev_oh = F.one_hot(prev_ids, num_classes=num_codes).to(dtype=torch.float32)
    mask_raw = radio_mask[1:].to(device=device)
    mask_b = mask_raw if mask_raw.dtype == torch.bool else (mask_raw > 0.5)
    mask_f = mask_b.to(dtype=torch.float32)
    return (torch.matmul(mask_f, prev_oh) > 0.5).to(torch.float32)


def shuffle_alive_radio_embeddings(
    prev_emb: torch.Tensor,
    prev_alive: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Permute ``prev_emb`` strictly among alive senders, preserving dead-sender zero slots.

    Prevents dead-zero injection when measuring content-specific radio causality (KL or WR
    under shuffled radio). Uses a private CPU ``generator`` when provided so global torch RNG
    stays synchronized for paired CRN ablations.
    """
    orig_shape = prev_emb.shape
    code_dim = orig_shape[-1]
    flat_emb = prev_emb.reshape(-1, code_dim)
    flat_alive = prev_alive.reshape(-1).to(device=flat_emb.device, dtype=torch.bool)
    alive_idx = torch.nonzero(flat_alive, as_tuple=False).reshape(-1)
    n_alive = int(alive_idx.numel())
    if n_alive < 2:
        return prev_emb.clone()

    if generator is not None:
        perm_cpu = torch.randperm(n_alive, generator=generator)
        perm = perm_cpu.to(device=flat_emb.device)
    else:
        perm = torch.randperm(n_alive, device=flat_emb.device)
    out = flat_emb.clone()
    out[alive_idx] = flat_emb[alive_idx[perm]]
    return out.view(orig_shape)


def compute_rx_bias_reg(
    vq_radio: "SemanticallyAnchoredVQRadio",
    max_norm_weight: float = 1.0,
) -> torch.Tensor:
    """Training-only regularizer blocking bias shortcuts and ``rx_norm.weight`` norm explosion.

    1. Penalizes ``rx_norm.bias``, ``rx_out.bias``, and ``count_feat`` (last column of ``rx_out``)
       so the receiver cannot form a permutation-invariant ``has_any`` shortcut.
    2. Applies a hinge L2 penalty on ``|rx_norm.weight| > max_norm_weight`` so ``RadioRxAuxHeads``
       can lift ``rx_norm.weight`` from its ``0.1`` init into the audible regime (``~0.5-1.0``,
       matching ``||z_team_base||``) without ever exploding ``||r_t||``.
    """
    bias_pen = (
        vq_radio.rx_norm.bias.float().pow(2).mean()
        + 0.5 * vq_radio.rx_out.bias.float().pow(2).mean()
        + 0.25 * vq_radio.rx_out.weight.float()[:, -1].pow(2).mean()
    )
    weight_hinge = (vq_radio.rx_norm.weight.float().abs() - float(max_norm_weight)).clamp_min(0.0).pow(2).mean()
    return bias_pen + 2.0 * weight_hinge


@dataclass
class RadioBusState:
    """1-tick causal radio bus buffer carried per environment across simulation ticks."""

    prev_emb: torch.Tensor    # (N, A, 16)
    prev_id: torch.Tensor     # (N, A) long
    prev_xy: torch.Tensor     # (N, A, 2)
    prev_alive: torch.Tensor  # (N, A) bool
    prev_team: torch.Tensor   # (N, A) long
    has_prev: torch.Tensor    # (N,) bool

    def reset_where(self, done_mask: torch.Tensor | np.ndarray) -> "RadioBusState":
        """Zero bus state for environments where ``done_mask`` is True."""
        if not isinstance(done_mask, torch.Tensor):
            m = torch.as_tensor(done_mask, device=self.has_prev.device, dtype=torch.bool).reshape(-1)
        else:
            m = done_mask.to(device=self.has_prev.device, dtype=torch.bool).reshape(-1)
        keep_env = ~m  # (N,)
        keep_f = keep_env.to(self.prev_emb.dtype).view(-1, 1, 1)
        keep_a = keep_env.view(-1, 1)
        return RadioBusState(
            prev_emb=self.prev_emb * keep_f,
            prev_id=self.prev_id * keep_a.to(self.prev_id.dtype),
            prev_xy=self.prev_xy * keep_f,
            prev_alive=self.prev_alive & keep_a,
            prev_team=self.prev_team * keep_a.to(self.prev_team.dtype),
            has_prev=self.has_prev & keep_env,
        )

    def detach(self) -> "RadioBusState":
        return RadioBusState(
            prev_emb=self.prev_emb.detach(),
            prev_id=self.prev_id.detach(),
            prev_xy=self.prev_xy.detach(),
            prev_alive=self.prev_alive.detach(),
            prev_team=self.prev_team.detach(),
            has_prev=self.has_prev.detach(),
        )

    def clone_cpu(self) -> "RadioBusState":
        """Return a detached CPU clone of every tensor field (preserving ``None``)."""
        cloned: dict[str, torch.Tensor | None] = {}
        for f in dataclass_fields(self):
            val = getattr(self, f.name)
            if val is None:
                cloned[f.name] = None
            elif isinstance(val, torch.Tensor):
                cloned[f.name] = val.detach().to(device="cpu").clone()
            else:
                raise TypeError(
                    f"{type(self).__name__}.{f.name} must be torch.Tensor or None, got {type(val).__name__}"
                )
        return type(self)(**cloned)  # type: ignore[arg-type]

    def tile(self, k: int, device: torch.device | str) -> "RadioBusState":
        """Tile every tensor field along dim 0 by ``k`` on ``device`` (preserving ``None``)."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"tile factor k must be an int >= 1, got {k!r}")
        tiled: dict[str, torch.Tensor | None] = {}
        for f in dataclass_fields(self):
            val = getattr(self, f.name)
            if val is None:
                tiled[f.name] = None
            elif isinstance(val, torch.Tensor):
                if val.ndim < 1:
                    raise ValueError(
                        f"{type(self).__name__}.{f.name} must have ndim >= 1 to tile, got {val.ndim}"
                    )
                tiled[f.name] = (
                    val.detach().to(device=device).repeat(k, *(1,) * (val.ndim - 1)).contiguous()
                )
            else:
                raise TypeError(
                    f"{type(self).__name__}.{f.name} must be torch.Tensor or None, got {type(val).__name__}"
                )
        return type(self)(**tiled)  # type: ignore[arg-type]


class RadioChannel:
    """Strict Honest-View 1-tick causal radio channel enforcing team, blackout & proximity rules."""

    @staticmethod
    def init_state(
        n_envs: int,
        n_agents: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> RadioBusState:
        return RadioBusState(
            prev_emb=torch.zeros((n_envs, n_agents, VQ_CODE_DIM), device=device, dtype=dtype),
            prev_id=torch.zeros((n_envs, n_agents), device=device, dtype=torch.long),
            prev_xy=torch.zeros((n_envs, n_agents, 2), device=device, dtype=dtype),
            prev_alive=torch.zeros((n_envs, n_agents), device=device, dtype=torch.bool),
            prev_team=torch.zeros((n_envs, n_agents), device=device, dtype=torch.long),
            has_prev=torch.zeros((n_envs,), device=device, dtype=torch.bool),
        )

    @staticmethod
    def compute_mask(
        rx_xy: torch.Tensor,
        rx_alive: torch.Tensor,
        rx_team: torch.Tensor,
        bus_state: RadioBusState,
        rule_card: torch.Tensor | None = None,
        rule_flags: torch.Tensor | int | None = None,
        radio_range: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Compute strict Honest-View radio mask ``(N, A, A)`` bool (receiver i, sender j).

        Enforces:
          - Strict 1-tick causal delay (``bus_state.has_prev[e]``)
          - Receiver alive & sender alive on previous tick
          - No self-hearing (``i != j``)
          - Same-team isolation (``rx_team[e, i] == prev_team[e, j]``)
          - ``RULE_COMMS_BLACKOUT`` mutes all radio links
          - ``RULE_PROXIMITY_RADIO`` clips strictly to ``dist(rx_xy[i], prev_xy[j]) <= radio_range``
        """
        n_envs, n_agents, _ = rx_xy.shape
        device = rx_xy.device
        dtype = rx_xy.dtype

        blackout = torch.zeros((n_envs,), device=device, dtype=torch.bool)
        prox = torch.zeros((n_envs,), device=device, dtype=torch.bool)

        if rule_flags is not None:
            if isinstance(rule_flags, int):
                rf = torch.full((n_envs,), rule_flags, device=device, dtype=torch.long)
            else:
                rf = torch.as_tensor(rule_flags, device=device, dtype=torch.long).reshape(-1)
                if rf.numel() == 1 and n_envs > 1:
                    rf = rf.expand(n_envs)
            blackout = blackout | ((rf & RULE_COMMS_BLACKOUT) != 0)
            prox = prox | ((rf & RULE_PROXIMITY_RADIO) != 0)

        if rule_card is not None:
            rc = rule_card.to(device=device)
            if rc.ndim == 1:
                rc = rc.unsqueeze(0).expand(n_envs, -1)
            elif rc.shape[0] == 1 and n_envs > 1:
                rc = rc.expand(n_envs, -1)
            # Verified against fill_rule_card() in sim/tactiswarm_core.c:
            # out_card[8 + b] = (rule_flags & (1u << b)) ? 1 : 0
            # b=1 -> idx 9 (RULE_PROXIMITY_RADIO), b=2 -> idx 10 (RULE_COMMS_BLACKOUT)
            prox = prox | (rc[:, 9] > 0.5)
            blackout = blackout | (rc[:, 10] > 0.5)

        if radio_range is None:
            rng_t = torch.full((n_envs, 1, 1), DEFAULT_RADIO_RANGE, device=device, dtype=dtype)
        elif isinstance(radio_range, (int, float)):
            rng_t = torch.full((n_envs, 1, 1), float(radio_range), device=device, dtype=dtype)
        else:
            r_in = torch.as_tensor(radio_range, device=device, dtype=dtype).reshape(-1)
            if r_in.numel() == 1 and n_envs > 1:
                r_in = r_in.expand(n_envs)
            rng_t = r_in.view(n_envs, 1, 1)

        has_prev = bus_state.has_prev.to(device=device, dtype=torch.bool).view(n_envs, 1, 1)
        rx_ok = rx_alive.to(device=device, dtype=torch.bool).unsqueeze(2)                # (N, A, 1)
        tx_ok = bus_state.prev_alive.to(device=device, dtype=torch.bool).unsqueeze(1)   # (N, 1, A)
        not_self = ~torch.eye(n_agents, device=device, dtype=torch.bool).unsqueeze(0)   # (1, A, A)
        same_team = (
            rx_team.to(device=device, dtype=torch.long).unsqueeze(2)
            == bus_state.prev_team.to(device=device, dtype=torch.long).unsqueeze(1)
        )
        not_blackout = (~blackout).view(n_envs, 1, 1)

        prev_xy = bus_state.prev_xy.to(device=device, dtype=dtype)
        diff = rx_xy.unsqueeze(2) - prev_xy.unsqueeze(1)  # (N, A, A, 2)
        dist_sq = (diff * diff).sum(dim=-1)  # (N, A, A)
        in_range = (~prox).view(n_envs, 1, 1) | (dist_sq <= rng_t * rng_t)

        return has_prev & rx_ok & tx_ok & not_self & same_team & not_blackout & in_range

    @staticmethod
    def advance_state(
        bus_state: RadioBusState,
        tx_emb: torch.Tensor,
        tx_id: torch.Tensor,
        tx_xy: torch.Tensor,
        tx_alive: torch.Tensor,
        tx_team: torch.Tensor,
    ) -> RadioBusState:
        """Advance radio bus by 1 tick so current transmissions become next tick's ``prev_*``."""
        del bus_state
        n_envs = tx_emb.shape[0]
        alive_b = tx_alive.bool()
        alive_f = alive_b.to(tx_emb.dtype).unsqueeze(-1)
        return RadioBusState(
            prev_emb=tx_emb.detach() * alive_f,
            prev_id=tx_id.detach().long() * alive_b.long(),
            prev_xy=tx_xy.detach().to(tx_emb.dtype),
            prev_alive=alive_b.detach(),
            prev_team=tx_team.detach().long(),
            has_prev=torch.ones((n_envs,), device=tx_emb.device, dtype=torch.bool),
        )


class RadioSemanticAnchorProjector(nn.Module):
    """Training-only linear projection mapping 16-dim radio codebook vectors into 1024-dim text space."""

    def __init__(self, code_dim: int = VQ_CODE_DIM, text_dim: int = VQ_TEXT_DIM) -> None:
        super().__init__()
        self.code_dim = code_dim
        self.text_dim = text_dim
        self.proj = nn.Linear(code_dim, text_dim, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1.0 / math.sqrt(code_dim))

    @property
    def weight(self) -> torch.Tensor:
        return self.proj.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class RadioRxAuxHeads(nn.Module):
    """Training-only fixed-scale weight-normalized probes on received radio embeddings ``r_t``.

    Uses fixed-scale weight-normalized linear probes (``||w|| = logit_scale``) directly on
    ``r_t`` (paired with ``compute_rx_bias_reg``'s hinge cap at ``|rx_norm.weight| <= 1.0``)
    so auxiliary BCE shapes both the information content and audible amplitude of ``r_t``
    without allowing norm explosion. All computations are static-shape, branchless, and
    zero-host-sync for ``torch.compile`` and CUDA-graph compatibility.
    """

    def __init__(
        self,
        in_dim: int = VQ_OUT_DIM,
        summary_dim: int = RADIO_SUMMARY_DIM,
        num_codes: int = VQ_NUM_CODES,
        logit_scale: float = 3.0,
        codebag_pos_weight: float = 4.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.summary_dim = int(summary_dim)
        self.num_codes = int(num_codes)
        self.logit_scale = float(logit_scale)

        self.summary_weight = nn.Parameter(torch.empty(self.summary_dim, self.in_dim))
        self.summary_bias = nn.Parameter(torch.zeros(self.summary_dim))
        self.codebag_weight = nn.Parameter(torch.empty(self.num_codes, self.in_dim))
        self.codebag_bias = nn.Parameter(torch.zeros(self.num_codes))
        self.register_buffer(
            "codebag_pos_weight",
            torch.full((self.num_codes,), float(codebag_pos_weight), dtype=torch.float32),
        )

        nn.init.normal_(self.summary_weight, mean=0.0, std=1.0 / math.sqrt(max(self.in_dim, 1)))
        nn.init.normal_(self.codebag_weight, mean=0.0, std=1.0 / math.sqrt(max(self.in_dim, 1)))

    def forward(self, r_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute fixed-scale weight-normalized fp32 ``(summary_logits, codebag_logits)``."""
        r_f = r_t.float()
        w_sum = F.normalize(self.summary_weight.float(), dim=-1, eps=1e-6) * self.logit_scale
        w_cb = F.normalize(self.codebag_weight.float(), dim=-1, eps=1e-6) * self.logit_scale
        summary_logits = F.linear(r_f, w_sum, self.summary_bias.float())
        codebag_logits = F.linear(r_f, w_cb, self.codebag_bias.float())
        return summary_logits, codebag_logits

    def compute_loss(
        self,
        r_seq: torch.Tensor,
        summary_targets: torch.Tensor,
        summary_valid: torch.Tensor,
        code_ids: torch.Tensor,
        radio_mask: torch.Tensor,
        *,
        codebag_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Compute branchless, static-shape, zero-sync fp32 BCE losses over ``r_seq[1:]``.

        Args:
            r_seq: ``(T, N, A, in_dim)`` received radio embeddings.
            summary_targets: Precomputed ``(T-1, N, A, summary_dim)`` float32 targets.
            summary_valid: Precomputed ``(T-1, N, A)`` bool validity mask.
            code_ids: Live ``(T, N, A)`` transmitted discrete code IDs (detached internally).
            radio_mask: ``(T, N, A, A)`` causal 1-tick radio mask.
            codebag_weight: Relative weight on multi-hot codebag BCE loss.
        """
        zero = r_seq.new_zeros((), dtype=torch.float32)
        if r_seq.shape[0] < 2:
            return {
                "loss_summary": zero,
                "loss_codebag": zero,
                "loss_total": zero,
                "valid_count": zero,
            }

        dev_type = r_seq.device.type if r_seq.device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            with torch.no_grad():
                codebag_targets = extract_heard_codebag_targets(
                    code_ids.detach(), radio_mask, num_codes=self.num_codes
                )
            r_in = r_seq[1:].float()
            vf = summary_valid.to(device=r_in.device, dtype=torch.float32)
            vsum = vf.sum()
            denom = vsum.clamp_min(1.0)

            summary_logits, codebag_logits = self.forward(r_in)
            sum_t = summary_targets.to(device=r_in.device, dtype=torch.float32)
            cb_t = codebag_targets.to(device=r_in.device, dtype=torch.float32)

            sum_bce = F.binary_cross_entropy_with_logits(
                summary_logits, sum_t, reduction="none"
            ).mean(dim=-1)
            cb_bce = F.binary_cross_entropy_with_logits(
                codebag_logits, cb_t, pos_weight=self.codebag_pos_weight, reduction="none"
            ).mean(dim=-1)

            loss_summary = (sum_bce * vf).sum() / denom
            loss_codebag = (cb_bce * vf).sum() / denom
            loss_total = loss_summary + float(codebag_weight) * loss_codebag

        return {
            "loss_summary": loss_summary,
            "loss_codebag": loss_codebag,
            "loss_total": loss_total,
            "valid_count": vsum,
        }


class SemanticallyAnchoredVQRadio(nn.Module):
    """32-code VQ-Radio bottleneck (24 grounded + 8 emergent) with permutation-invariant receiver."""

    def __init__(
        self,
        d_model: int = 128,
        team_dim: int = 24,
        num_codes: int = VQ_NUM_CODES,
        num_grounded: int = VQ_NUM_GROUNDED,
        code_dim: int = VQ_CODE_DIM,
        out_dim: int = VQ_OUT_DIM,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.team_dim = team_dim
        self.num_codes = num_codes
        self.num_grounded = num_grounded
        self.num_emergent = num_codes - num_grounded
        self.code_dim = code_dim
        self.out_dim = out_dim
        self.scale = 1.0 / math.sqrt(code_dim)

        # Transmitter: [h_t (d_model), z_team (team_dim)] -> 64 -> 16 -> LayerNorm(16)
        self.tx_proj = nn.Sequential(
            nn.Linear(d_model + team_dim, 64),
            nn.SiLU(),
            nn.Linear(64, code_dim),
            nn.LayerNorm(code_dim),
        )
        nn.init.orthogonal_(self.tx_proj[0].weight, math.sqrt(2.0))
        nn.init.zeros_(self.tx_proj[0].bias)
        nn.init.orthogonal_(self.tx_proj[2].weight, 1.0)
        nn.init.zeros_(self.tx_proj[2].bias)

        # 32 x 16 discrete radio codebook (0..23 grounded, 24..31 emergent)
        self.codebook = nn.Parameter(torch.empty(num_codes, code_dim))
        self.init_from_anchors(build_radio_anchor_embeddings(backend="hash"))

        # Permutation-invariant masked cross-attention receiver
        self.rx_q = nn.Linear(d_model, code_dim)
        self.rx_k = nn.Linear(code_dim, code_dim)
        self.rx_v = nn.Linear(code_dim, code_dim)
        nn.init.orthogonal_(self.rx_q.weight, 1.0)
        nn.init.zeros_(self.rx_q.bias)
        nn.init.orthogonal_(self.rx_k.weight, 1.0)
        nn.init.zeros_(self.rx_k.bias)
        nn.init.orthogonal_(self.rx_v.weight, 1.0)
        nn.init.zeros_(self.rx_v.bias)

        # ZERO-INIT output projection so residual addition starts at exact identity!
        # Scale rx_norm.weight to 0.1 so tiny initial rx_out weight updates (~1e-4)
        # are not amplified by LayerNorm into O(1.0) random noise injected into z_team.
        self.rx_out = nn.Linear(2 * code_dim + 1, out_dim)
        nn.init.zeros_(self.rx_out.weight)
        nn.init.zeros_(self.rx_out.bias)
        self.rx_norm = nn.LayerNorm(out_dim)
        nn.init.constant_(self.rx_norm.weight, 0.1)
        nn.init.zeros_(self.rx_norm.bias)

        # Dead-code tracking buffers
        self.register_buffer("ema_usage", torch.full((num_codes,), 1.0 / num_codes, dtype=torch.float32))
        self.register_buffer("dead_steps", torch.zeros((num_codes,), dtype=torch.long))

    @torch.no_grad()
    def init_from_anchors(self, anchor_embs: torch.Tensor) -> None:
        """Initialize grounded codebook rows ``0..23`` via SVD of anchor embeddings and
        emergent rows ``24..31`` via deterministic orthogonalized vectors."""
        dev = self.codebook.device
        dt = self.codebook.dtype
        anc = anchor_embs.to(device="cpu", dtype=torch.float32)
        if anc.shape[0] < self.num_grounded:
            raise ValueError(f"Expected at least {self.num_grounded} anchor embeddings, got {anc.shape[0]}")
        anc = anc[: self.num_grounded]

        # SVD projection into code_dim-dimensional subspace
        _, _, vh = torch.linalg.svd(anc, full_matrices=False)
        basis = vh[: self.code_dim]  # (r, text_dim)
        grounded = anc @ basis.T     # (24, r)
        if grounded.shape[1] < self.code_dim:
            pad = torch.zeros((self.num_grounded, self.code_dim - grounded.shape[1]), dtype=torch.float32)
            grounded = torch.cat([grounded, pad], dim=1)
        grounded = F.normalize(grounded, dim=-1, eps=1e-8)

        # Orthogonalized emergent slots 24..31
        if self.num_emergent > 0:
            gen = torch.Generator(device="cpu").manual_seed(20260401)
            raw_e = torch.randn((self.code_dim, self.num_emergent), generator=gen, dtype=torch.float32)
            q_mat, _ = torch.linalg.qr(raw_e, mode="reduced")  # (code_dim, num_emergent)
            emergent = F.normalize(q_mat.T, dim=-1, eps=1e-8)  # (num_emergent, code_dim)
            init_cb = torch.cat([grounded, emergent], dim=0)
        else:
            init_cb = grounded

        self.codebook.copy_(init_cb.to(device=dev, dtype=dt))

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        st["_cpu_fast_tx"] = None
        st["_cpu_fast_rx"] = None
        return st

    def _get_cpu_fast_tx(self) -> tuple[Any, ...] | None:
        d = self.__dict__
        if d.get("training", True):
            return None
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return None
        mods = self._modules
        tp = mods.get("tx_proj")
        cb = self._parameters.get("codebook")
        cached = d.get("_cpu_fast_tx")
        if cached is not None:
            r_mods, r_params, data = cached
            tm = r_mods[0]._modules
            if (
                tp is r_mods[0]
                and len(tm) == 4
                and tm.get("0") is r_mods[1]
                and tm.get("1") is r_mods[2]
                and tm.get("2") is r_mods[3]
                and tm.get("3") is r_mods[4]
                and cb is r_params[-1][2]
            ):
                ok = True
                for m in r_mods:
                    if m._forward_hooks or m._forward_pre_hooks:
                        ok = False
                        break
                if ok:
                    for owner, attr, t, ver, ptr in r_params:
                        if owner._parameters.get(attr) is not t or t._version != ver or t.data_ptr() != ptr:
                            ok = False
                            break
                if ok:
                    return data
        if (
            cb is None
            or cb.device.type != "cpu"
            or cb.dtype != torch.float32
            or type(tp) is not nn.Sequential
            or len(tp) != 4
            or type(tp[0]) is not nn.Linear
            or type(tp[1]) is not nn.SiLU
            or type(tp[2]) is not nn.Linear
            or type(tp[3]) is not nn.LayerNorm
        ):
            d["_cpu_fast_tx"] = None
            return None
        t0, t1, t2, t3 = tp[0], tp[1], tp[2], tp[3]
        r_mods = (tp, t0, t1, t2, t3)
        if any(m._forward_hooks or m._forward_pre_hooks for m in r_mods):
            d["_cpu_fast_tx"] = None
            return None
        entries = (
            (t0, "weight", t0.weight), (t0, "bias", t0.bias),
            (t2, "weight", t2.weight), (t2, "bias", t2.bias),
            (t3, "weight", t3.weight), (t3, "bias", t3.bias),
            (self, "codebook", cb),
        )
        r_params = []
        for owner, attr, t in entries:
            if t is not None:
                if t.device.type != "cpu" or t.dtype != torch.float32:
                    d["_cpu_fast_tx"] = None
                    return None
                r_params.append((owner, attr, t, t._version, t.data_ptr()))
        data = (t0.weight, t0.bias, t2.weight, t2.bias, t3.normalized_shape, t3.weight, t3.bias, t3.eps, cb)
        d["_cpu_fast_tx"] = (r_mods, tuple(r_params), data)
        return data

    def _get_cpu_fast_rx(self) -> tuple[Any, ...] | None:
        d = self.__dict__
        if d.get("training", True):
            return None
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return None
        mods = self._modules
        cached = d.get("_cpu_fast_rx")
        if cached is not None:
            r_mods, r_params, data = cached
            if (
                mods.get("rx_q") is r_mods[0]
                and mods.get("rx_k") is r_mods[1]
                and mods.get("rx_v") is r_mods[2]
                and mods.get("rx_out") is r_mods[3]
                and mods.get("rx_norm") is r_mods[4]
            ):
                ok = True
                for m in r_mods:
                    if m._forward_hooks or m._forward_pre_hooks:
                        ok = False
                        break
                if ok:
                    for owner, attr, t, ver, ptr in r_params:
                        if owner._parameters.get(attr) is not t or t._version != ver or t.data_ptr() != ptr:
                            ok = False
                            break
                if ok:
                    return data
        rq = mods.get("rx_q")
        rk = mods.get("rx_k")
        rv = mods.get("rx_v")
        ro = mods.get("rx_out")
        rn = mods.get("rx_norm")
        if (
            type(rq) is not nn.Linear
            or type(rk) is not nn.Linear
            or type(rv) is not nn.Linear
            or type(ro) is not nn.Linear
            or type(rn) is not nn.LayerNorm
        ):
            d["_cpu_fast_rx"] = None
            return None
        r_mods = (rq, rk, rv, ro, rn)
        if any(m._forward_hooks or m._forward_pre_hooks for m in r_mods):
            d["_cpu_fast_rx"] = None
            return None
        entries = (
            (rq, "weight", rq.weight), (rq, "bias", rq.bias),
            (rk, "weight", rk.weight), (rk, "bias", rk.bias),
            (rv, "weight", rv.weight), (rv, "bias", rv.bias),
            (ro, "weight", ro.weight), (ro, "bias", ro.bias),
            (rn, "weight", rn.weight), (rn, "bias", rn.bias),
        )
        r_params = []
        for owner, attr, t in entries:
            if t is not None:
                if t.device.type != "cpu" or t.dtype != torch.float32:
                    d["_cpu_fast_rx"] = None
                    return None
                r_params.append((owner, attr, t, t._version, t.data_ptr()))
        data = (
            d["scale"],
            rq.weight, rq.bias, rk.weight, rk.bias, rv.weight, rv.bias,
            ro.weight, ro.bias, rn.normalized_shape, rn.weight, rn.bias, rn.eps,
        )
        d["_cpu_fast_rx"] = (r_mods, tuple(r_params), data)
        return data

    def transmit(self, h_t: torch.Tensor, z_team: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode ``(h_t, z_team)`` into a quantized discrete radio message with STE."""
        if (
            not self.__dict__.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and h_t.device.type == "cpu"
            and h_t.dtype == torch.float32
            and z_team.dtype == torch.float32
        ):
            fast = self._get_cpu_fast_tx()
            if fast is not None:
                t0w, t0b, t2w, t2b, t3sh, t3w, t3b, t3e, cb = fast
                x = torch.cat((h_t, z_team), dim=-1)
                x = torch._C._nn.silu(_C_LINEAR(x, t0w, t0b))
                x = _C_LINEAR(x, t2w, t2b)
                z_e = _C_LAYER_NORM(x, t3sh, t3w, t3b, t3e)
                dists_sq = (z_e.unsqueeze(-2) - cb).square().sum(dim=-1)
                code_ids = dists_sq.argmin(dim=-1)
                e_q = torch.embedding(cb, code_ids)
                return {
                    "z_e": z_e,
                    "z_q": e_q,
                    "code_ids": code_ids,
                    "dists_sq": dists_sq,
                }
        z_e = self.tx_proj(torch.cat([h_t, z_team], dim=-1))  # (*, 16)
        dists_sq = (z_e.unsqueeze(-2) - self.codebook).pow(2).sum(dim=-1)  # (*, 32)
        code_ids = dists_sq.argmin(dim=-1)  # (*,)
        e_q = F.embedding(code_ids, self.codebook)  # (*, 16)
        z_q = z_e + (e_q - z_e).detach()
        return {
            "z_e": z_e,
            "z_q": z_q,
            "code_ids": code_ids,
            "dists_sq": dists_sq,
        }

    def _receive_batched(
        self,
        h_t: torch.Tensor,      # (N, A, D)
        prev_emb: torch.Tensor, # (N, S, 16)
        radio_mask: torch.Tensor,  # (N, A, S)
    ) -> torch.Tensor:
        if (
            not self.__dict__.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and h_t.device.type == "cpu"
            and h_t.dtype == torch.float32
            and prev_emb.device.type == "cpu"
            and prev_emb.dtype == torch.float32
            and radio_mask.device.type == "cpu"
        ):
            fast = self._get_cpu_fast_rx()
            if fast is not None:
                sc, rqw, rqb, rkw, rkb, rvw, rvb, row, rob, rnsh, rnw, rnb, rne = fast
                mask_bool = radio_mask if radio_mask.dtype == torch.bool else radio_mask.to(torch.bool)
                mask_f = mask_bool.to(torch.float32)
                sender_valid = mask_bool.any(dim=1).unsqueeze(-1)  # (N, S, 1)
                prev_emb = torch.where(
                    sender_valid,
                    prev_emb,
                    torch.zeros((), dtype=prev_emb.dtype, device=prev_emb.device),
                )
                q = _C_LINEAR(h_t, rqw, rqb)
                k = _C_LINEAR(prev_emb, rkw, rkb)
                v = _C_LINEAR(prev_emb, rvw, rvb)
                scores = torch.bmm(q, k.transpose(1, 2)) * sc
                scores = scores.masked_fill(~mask_bool, -1e9)
                attn = F.softmax(scores, dim=-1) * mask_f
                attn_ctx = torch.bmm(attn, v)
                count = mask_f.sum(dim=-1, keepdim=True)
                mean_pool = torch.bmm(mask_f, prev_emb) / count.clamp_min(1.0)
                pooled = torch.cat((attn_ctx, mean_pool, count * (1.0 / 12.0)), dim=-1)
                r_t = _C_LAYER_NORM(_C_LINEAR(pooled, row, rob), rnsh, rnw, rnb, rne)
                return r_t * (count > 0.0).to(torch.float32)

        mask_bool = radio_mask.to(device=h_t.device, dtype=torch.bool)  # (N, A, S)
        mask_f = mask_bool.to(h_t.dtype)                                # (N, A, S)
        sender_valid = mask_bool.any(dim=1).unsqueeze(-1)               # (N, S, 1)
        prev_emb = torch.where(
            sender_valid,
            prev_emb,
            torch.zeros((), dtype=prev_emb.dtype, device=prev_emb.device),
        )

        q = self.rx_q(h_t)                        # (N, A, 16)
        k = self.rx_k(prev_emb)                   # (N, S, 16)
        v = self.rx_v(prev_emb)                   # (N, S, 16)

        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale  # (N, A, S)
        neg_val = -1e4 if scores.dtype == torch.float16 else -1e9
        scores = scores.masked_fill(~mask_bool, neg_val)

        # Multiply by float mask AFTER softmax so all-zero rows produce exact 0 with finite grads.
        attn = F.softmax(scores, dim=-1) * mask_f              # (N, A, S)
        attn_ctx = torch.bmm(attn, v)                          # (N, A, 16)

        count = mask_f.sum(dim=-1, keepdim=True)               # (N, A, 1)
        mean_pool = torch.bmm(mask_f, prev_emb) / count.clamp_min(1.0)  # (N, A, 16)
        count_feat = count / 12.0                              # scale-agnostic normalized count

        pooled = torch.cat([attn_ctx, mean_pool, count_feat], dim=-1)  # (N, A, 33)
        r_t = self.rx_norm(self.rx_out(pooled))                # (N, A, 24)
        has_any = (count > 0.0).to(r_t.dtype)                  # (N, A, 1)
        return r_t * has_any

    def receive(
        self,
        h_t: torch.Tensor,
        prev_emb: torch.Tensor,
        radio_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly permutation-invariant, masked-row NaN-safe radio receiver over incoming teammate codes.

        Supports:
          - 2D single squad: ``h_t (A, D), prev_emb (S, 16), radio_mask (A, S) -> (A, 24)``
          - 2D per-agent senders: ``h_t (B, D), prev_emb (B, S, 16), radio_mask (B, S) -> (B, 24)``
          - 2D flat env-agents: ``h_t (N*A, D), prev_emb (N, S, 16), radio_mask (N, A, S) -> (N*A, 24)``
          - 3D batched envs: ``h_t (N, A, D), prev_emb (N, S, 16), radio_mask (N, A, S) -> (N, A, 24)``
          - ND sequences: ``h_t (*lead, A, D), prev_emb (*lead, S, 16), radio_mask (*lead, A, S) -> (*lead, A, 24)``
        """
        if h_t.ndim == 2 and prev_emb.ndim == 2 and radio_mask.ndim == 2:
            out = self._receive_batched(h_t.unsqueeze(0), prev_emb.unsqueeze(0), radio_mask.unsqueeze(0))
            return out.squeeze(0)

        if h_t.ndim == 2 and prev_emb.ndim == 3 and radio_mask.ndim == 2:
            out = self._receive_batched(h_t.unsqueeze(1), prev_emb, radio_mask.unsqueeze(1))
            return out.squeeze(1)

        if h_t.ndim == 2 and prev_emb.ndim == 3 and radio_mask.ndim == 3:
            n_envs, n_agents, _ = radio_mask.shape
            if h_t.shape[0] != n_envs * n_agents:
                raise ValueError(
                    f"Flat h_t batch {h_t.shape[0]} does not match radio_mask {radio_mask.shape[:2]}"
                )
            out = self._receive_batched(h_t.reshape(n_envs, n_agents, -1), prev_emb, radio_mask)
            return out.reshape(n_envs * n_agents, self.out_dim)

        if h_t.ndim == 3 and prev_emb.ndim == 3 and radio_mask.ndim == 3:
            return self._receive_batched(h_t, prev_emb, radio_mask)

        if h_t.ndim >= 4 and prev_emb.ndim == h_t.ndim and radio_mask.ndim == h_t.ndim:
            lead = h_t.shape[:-2]
            n_flat = math.prod(lead)
            a_cnt = h_t.shape[-2]
            s_cnt = prev_emb.shape[-2]
            out = self._receive_batched(
                h_t.reshape(n_flat, a_cnt, -1),
                prev_emb.reshape(n_flat, s_cnt, -1),
                radio_mask.reshape(n_flat, a_cnt, s_cnt),
            )
            return out.reshape(*lead, a_cnt, self.out_dim)

        raise ValueError(
            f"Unsupported shapes for receive(): h_t={tuple(h_t.shape)}, "
            f"prev_emb={tuple(prev_emb.shape)}, radio_mask={tuple(radio_mask.shape)}"
        )

    def compute_losses(
        self,
        tx_out: dict[str, torch.Tensor],
        alive_mask: torch.Tensor | None = None,
        anchor_projector: RadioSemanticAnchorProjector | None = None,
        anchor_embeddings: torch.Tensor | None = None,
        ground_targets: torch.Tensor | None = None,
        ground_mask: torch.Tensor | None = None,
        beta: float = 0.25,
        tau_q: float = 0.5,
        tau_s: float = 0.1,
        sem_weight: float = 0.15,
        ent_weight: float = 0.05,
        ground_weight: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Compute VQ codebook/commitment, semantic anchor InfoNCE, marginal entropy, and grounding losses."""
        z_e = tx_out["z_e"].reshape(-1, self.code_dim)
        code_ids = tx_out["code_ids"].reshape(-1).long()
        dists_sq = tx_out["dists_sq"].reshape(-1, self.num_codes)

        device = z_e.device
        dtype = z_e.dtype
        n_total = z_e.shape[0]

        if alive_mask is None:
            alive_f = torch.ones((n_total,), device=device, dtype=dtype)
        else:
            alive_f = alive_mask.reshape(-1).to(device=device, dtype=dtype)
        alive_sum = alive_f.sum()
        denom = alive_sum.clamp_min(1.0)

        # 1. VQ codebook + commitment loss
        e_q = F.embedding(code_ids, self.codebook)
        cb_err = (e_q - z_e.detach()).pow(2).mean(dim=-1)
        cm_err = (z_e - e_q.detach()).pow(2).mean(dim=-1)
        loss_vq = ((cb_err + beta * cm_err) * alive_f).sum() / denom

        # 2. Semantic anchor symmetric InfoNCE alignment on grounded slots 0..23
        if anchor_projector is not None and anchor_embeddings is not None:
            e_grounded = self.codebook[: self.num_grounded]
            p_proj = F.normalize(anchor_projector(e_grounded), dim=-1, eps=1e-6)
            t_anc = F.normalize(
                anchor_embeddings[: self.num_grounded].to(device=device, dtype=dtype),
                dim=-1,
                eps=1e-6,
            )
            logits_sem = (p_proj @ t_anc.T) / max(tau_s, 1e-4)
            labels_sem = torch.arange(self.num_grounded, device=device, dtype=torch.long)
            loss_sem = 0.5 * (
                F.cross_entropy(logits_sem, labels_sem)
                + F.cross_entropy(logits_sem.T, labels_sem)
            )
        else:
            loss_sem = z_e.new_zeros(())

        # 3. Marginal codebook utilization entropy regularization (maximize entropy -> minimize max_ent - H)
        # Compute strictly in fp32 so clamp_min(1e-8) cannot underflow to 0.0 under fp16 autocast (0 * -inf = NaN).
        has_alive = alive_sum > 0.0
        with torch.amp.autocast(device_type=device.type, enabled=False):
            alive_f32 = alive_f.float()
            denom_f32 = alive_f32.sum().clamp_min(1.0)
            p_soft = F.softmax(-dists_sq.float() / max(tau_q, 1e-4), dim=-1)
            p_bar = (p_soft * alive_f32.unsqueeze(-1)).sum(dim=0) / denom_f32
            ent = -(p_bar * p_bar.clamp_min(1e-8).log()).sum()
            loss_ent_raw = (math.log(self.num_codes) - ent).clamp_min(0.0)
            loss_ent = torch.where(has_alive, loss_ent_raw, loss_ent_raw.new_zeros(()))

        # 4. Weak grounding cross-entropy on honest tactical states
        if ground_targets is not None:
            gt = ground_targets.reshape(-1).to(device=device, dtype=torch.long)
            valid_gt = (gt >= 0) & (gt < self.num_codes)
            if ground_mask is not None:
                gm = alive_f * ground_mask.reshape(-1).to(device=device, dtype=dtype) * valid_gt.to(dtype)
            else:
                gm = alive_f * valid_gt.to(dtype)
            gm_sum = gm.sum()
            logits_g = -dists_sq / max(tau_q, 1e-4)
            ce_g = F.cross_entropy(logits_g, gt.clamp(0, self.num_codes - 1), reduction="none")
            loss_ground = (ce_g * gm).sum() / gm_sum.clamp_min(1.0)
        else:
            loss_ground = z_e.new_zeros(())

        loss_total = (
            loss_vq
            + sem_weight * loss_sem
            + ent_weight * loss_ent
            + ground_weight * loss_ground
        )

        # Hard usage diagnostics (branchless fp32 scatter_add_, zero host syncs)
        with torch.no_grad():
            alive_w = (alive_f > 0.5).to(torch.float32)
            counts = torch.zeros((self.num_codes,), device=device, dtype=torch.float32)
            counts.scatter_add_(0, code_ids.clamp(0, self.num_codes - 1), alive_w)
            counts_sum = counts.sum()
            probs = counts / counts_sum.clamp_min(1.0)
            perp_raw = torch.exp(-(probs * probs.clamp_min(1e-10).log()).sum()).to(dtype)
            has_counts = has_alive & (counts_sum > 0.0)
            perplexity = torch.where(has_counts, perp_raw, z_e.new_zeros(()))
            active_grounded = (counts[: self.num_grounded] > 0.5).sum().to(dtype)
            active_emergent = (counts[self.num_grounded :] > 0.5).sum().to(dtype)

        return {
            "loss_vq": loss_vq,
            "loss_sem": loss_sem,
            "loss_ent": loss_ent,
            "loss_ground": loss_ground,
            "loss_total": loss_total,
            "perplexity": perplexity,
            "active_grounded": active_grounded,
            "active_emergent": active_emergent,
        }

    @torch.no_grad()
    def revive_dead_codes(
        self,
        z_e: torch.Tensor,
        alive_mask: torch.Tensor | None = None,
        anchor_projector: RadioSemanticAnchorProjector | None = None,
        anchor_embeddings: torch.Tensor | None = None,
        patience: int = 20,
        threshold: float = 0.15 / VQ_NUM_CODES,
        ema_decay: float = 0.9,
    ) -> int:
        """Track EMA code usage and revive dead grounded (via P_omega^+ T_k) & emergent codes."""
        z_flat = z_e.detach().reshape(-1, self.code_dim)
        if z_flat.shape[0] == 0:
            return 0

        if alive_mask is not None:
            m = alive_mask.reshape(-1).to(device=z_flat.device, dtype=torch.bool)
        else:
            m = torch.ones((z_flat.shape[0],), device=z_flat.device, dtype=torch.bool)
        m_f = m.to(self.ema_usage.dtype)
        m_sum = m_f.sum()
        has_alive = m_sum > 0.0

        dists_sq = (z_flat.unsqueeze(1) - self.codebook.unsqueeze(0)).pow(2).sum(dim=-1)  # (M, 32)
        min_err, code_ids = dists_sq.min(dim=-1)

        counts = torch.zeros((self.num_codes,), device=z_flat.device, dtype=self.ema_usage.dtype)
        counts.scatter_add_(0, code_ids, m_f)
        batch_usage = counts / m_sum.clamp_min(1.0)

        new_ema = self.ema_usage * ema_decay + batch_usage * (1.0 - ema_decay)
        self.ema_usage.copy_(torch.where(has_alive, new_ema, self.ema_usage))
        is_low = self.ema_usage < threshold
        new_dead = torch.where(is_low, self.dead_steps + 1, torch.zeros_like(self.dead_steps))
        self.dead_steps.copy_(torch.where(has_alive, new_dead, self.dead_steps))

        if not bool((has_alive & (self.dead_steps >= patience)).any().item()):
            return 0

        dead_indices = torch.nonzero(self.dead_steps >= patience, as_tuple=False).reshape(-1)
        dead_list = dead_indices.cpu().tolist()
        if not dead_list:
            return 0

        # Precompute high-error candidate ordering over alive rows for emergent (or fallback) revival.
        min_err_masked = torch.where(m, min_err, torch.full_like(min_err, -1.0))
        err_order = torch.argsort(min_err_masked, descending=True)
        n_alive = max(int(m_sum.item()), 1)
        target_norm = self.codebook.norm(dim=-1).mean().clamp_min(1e-3)

        pinv_proj: torch.Tensor | None = None
        anc_dev: torch.Tensor | None = None
        if anchor_projector is not None and anchor_embeddings is not None:
            w_mat = anchor_projector.weight.detach().to(device=z_flat.device, dtype=torch.float32)  # (1024, 16)
            pinv_proj = torch.linalg.pinv(w_mat)  # (16, 1024)
            anc_dev = anchor_embeddings[: self.num_grounded].detach().to(device=z_flat.device, dtype=torch.float32)

        revived = 0
        emergent_cursor = 0
        for k in dead_list:
            if k < self.num_grounded and pinv_proj is not None and anc_dev is not None:
                preimage = pinv_proj @ anc_dev[k]  # (16,)
                norm_val = preimage.norm().clamp_min(1e-6)
                new_vec = (preimage / norm_val) * target_norm.to(preimage.dtype)
                self.codebook[k].copy_(new_vec.to(dtype=self.codebook.dtype))
            else:
                sample_idx = err_order[emergent_cursor % n_alive]
                emergent_cursor += 1
                jitter = torch.randn(self.code_dim, device=z_flat.device, dtype=self.codebook.dtype) * 0.01
                self.codebook[k].copy_(z_flat[sample_idx].to(dtype=self.codebook.dtype) + jitter)

            self.dead_steps[k] = 0
            self.ema_usage[k] = max(threshold * 2.0, 1.0 / self.num_codes)
            revived += 1

        return revived
