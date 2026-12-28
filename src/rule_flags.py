"""Lightweight checkpoint rule-flag resolution shared across eval and training entry points.

Intentionally depends only on the stdlib and ``sim.contract`` (never ``src.eval_v2`` or ``torch``),
so importing this module never triggers ``TORCHINDUCTOR_FX_GRAPH_CACHE`` or
``PYTORCH_CUDA_ALLOC_CONF`` environment mutations.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from sim.contract import (
    DEFAULT_RULE_FLAGS,
    NUM_AIM_DELTAS,
    NUM_STANCE_ACTS,
    NUM_STANCE_ACTS_DYN,
    RULE_AMMO_CQB,
    RULE_BALANCED_SPAWNS,
    RULE_DYNAMIC_MOVEMENT,
    RULE_FINE_AIM,
    RULE_HE_GRENADES,
    RULE_HUMAN_CONT_AIM,
    RULE_LEGACY_ACOUSTICS,
    RULE_LEGACY_DEFUSE,
    RULE_LEGACY_FLASH,
    RULE_LIVE_SWEPT_NAV,
    RULE_SMOKE_CQB_LOS,
    RULE_SMOOTH_NAV,
    RULE_TACTICAL_REALISM,
    RULE_TEAM_COMMS,
)


class ResolvedRuleFlags(NamedTuple):
    """Canonical rule flags resolved from a checkpoint's ``train_config`` and caller overrides."""

    resolved: int
    rule_flags_or: int
    rule_flags_clear: int
    explicit_rule_flags_clear: int


def resolve_checkpoint_rule_flags(
    agent: Any,
    train_config: Mapping[str, Any] | None,
    *,
    base_rule_flags: int = DEFAULT_RULE_FLAGS,
    caller_rule_flags_or: int = 0,
    caller_rule_flags_clear: int = 0,
    preserve_ckpt_or_bits: bool = False,
    infer_dynamic_movement_from_head: bool = False,
    live_swept_nav: bool | None = None,
    smooth_nav: bool | None = None,
    fine_aim: bool | None = None,
    smoke_cqb_los: bool | None = None,
    ammo_cqb: bool | None = None,
    dynamic_movement: bool | None = None,
    team_comms: bool | None = None,
    he_grenades: bool | None = None,
    legacy_defuse: bool = False,
    legacy_acoustics: bool = False,
    legacy_flash: bool = False,
) -> ResolvedRuleFlags:
    """Resolve ``(resolved, rule_flags_or, rule_flags_clear, explicit_rule_flags_clear)``.

    Single canonical implementation shared by ``src.eval_v2.evaluate_checkpoint``,
    ``src.nav_drill_bc._resolve_drill_rule_flags``,
    ``src.train_duel2d.resolve_tactiswarm_eval_rule_flags``, ``src.bc_warmstart.main``, and
    ``src.replay_collapse.evaluate_checkpoint_bits_per_tick``.

    - Honors ``rule_flags_or_resolved`` (else ``rule_flags_or``) and
      ``rule_flags_clear_resolved``, stripping ``RULE_HUMAN_CONT_AIM`` from checkpoint OR flags.
    - When ``preserve_ckpt_or_bits=True``, non-tristate checkpoint OR bits (such as
      ``RULE_PAPER_WALLS``) are merged into ``rule_flags_or`` unless cleared.
    - Infers ``head_on`` for ``RULE_FINE_AIM`` (``num_aim_deltas > NUM_AIM_DELTAS``) and
      ``RULE_AMMO_CQB`` (``num_stance_acts > NUM_STANCE_ACTS``), while keeping
      ``RULE_DYNAMIC_MOVEMENT`` decoupled from 8-action heads (RFC #188).
    - Auto-clears legacy default-ON bits when ``rule_flags_clear_resolved`` is absent:
      ``RULE_TEAM_COMMS`` when ``comms_trained`` is missing/falsy; ``RULE_TACTICAL_REALISM``
      when ``realism_rules_resolved`` (else ``realism_rules``) is literal ``False`` (unless
      ``rule_flags_or_resolved`` sets the bit); ``RULE_BALANCED_SPAWNS`` when
      ``balanced_spawns`` is literal ``False`` (unless ``rule_flags_or_resolved`` sets the bit);
      and ``RULE_HE_GRENADES`` when ``he_grenades`` is literal ``False``.
      Note: ``train_config["he_grenades"] is False`` intentionally clears ``RULE_HE_GRENADES``
      even when ``rule_flags_or_resolved`` contains the bit (unless the caller passes
      ``he_grenades=True`` or ``caller_rule_flags_or`` with ``RULE_HE_GRENADES``), matching
      ``viewer/server.py`` (``wants_he_grenades``) and
      ``tests/test_train_duel2d.py::test_tactiswarm_eval_uses_parent_rule_flags``.
    - Explicit caller overrides (``caller_rule_flags_or``, ``caller_rule_flags_clear``, and
      non-``None`` tri-state kwargs) always take precedence over checkpoint-derived values.
    """
    cfg = train_config if isinstance(train_config, Mapping) else {}
    raw_rf_val = cfg.get("rule_flags_or_resolved")
    if raw_rf_val is None:
        raw_rf_val = cfg.get("rule_flags_or", 0)
    raw_ckpt_rf_or = int(raw_rf_val or 0) & ~int(RULE_HUMAN_CONT_AIM)
    raw_ckpt_rf_clear = int(cfg.get("rule_flags_clear_resolved") or 0)
    caller_rf_or = int(caller_rule_flags_or)
    caller_rf_clear = int(caller_rule_flags_clear)
    # Honor checkpoint-resolved clears except on bits explicitly forced ON by caller rule_flags_or;
    # explicit_rf_clear tracks caller-supplied clears (and explicit False kwargs) separately so
    # section-forced rules (aim_dual, cqb_dual, hard_cqb, strategy) are never disabled by
    # checkpoint-derived clears while explicit caller clears still win.
    rule_flags_or = (
        (caller_rf_or | raw_ckpt_rf_or) if preserve_ckpt_or_bits else caller_rf_or
    )
    explicit_rf_clear = caller_rf_clear
    rule_flags_clear = caller_rf_clear | (raw_ckpt_rf_clear & ~caller_rf_or)

    def _resolve_tristate_flag(
        override: bool | None,
        bit: int,
        cfg_key: str,
        *,
        head_on: bool = False,
        default_on: bool = True,
    ) -> None:
        nonlocal rule_flags_or, rule_flags_clear, explicit_rf_clear
        b = int(bit)
        if override is True:
            rule_flags_or |= b
            rule_flags_clear &= ~b
            explicit_rf_clear &= ~b
            return
        if override is False:
            rule_flags_or &= ~b
            rule_flags_clear |= b
            explicit_rf_clear |= b
            return
        if (rule_flags_clear & b) != 0:
            return
        cfg_val = cfg.get(cfg_key)
        if head_on or bool(cfg_val) or ((raw_ckpt_rf_or & b) != 0):
            rule_flags_or |= b
        elif default_on and cfg_val is False and (caller_rf_or & b) == 0:
            rule_flags_clear |= b

    _resolve_tristate_flag(live_swept_nav, RULE_LIVE_SWEPT_NAV, "live_swept_nav")
    _resolve_tristate_flag(smooth_nav, RULE_SMOOTH_NAV, "smooth_nav")
    _resolve_tristate_flag(
        fine_aim,
        RULE_FINE_AIM,
        "fine_aim",
        head_on=int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)) > NUM_AIM_DELTAS,
    )
    _resolve_tristate_flag(smoke_cqb_los, RULE_SMOKE_CQB_LOS, "smoke_cqb_los")
    _resolve_tristate_flag(
        ammo_cqb,
        RULE_AMMO_CQB,
        "ammo_cqb",
        head_on=int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)) > NUM_STANCE_ACTS,
    )
    # RFC #188: TS_RULE_DYNAMIC_MOVEMENT (bit 24) is decoupled from AMMO_CQB; auto-enable it only when the
    # checkpoint trained with it (train_config or resolved rule flags), unless a caller opts into matching
    # agent_env_rule_flags() via infer_dynamic_movement_from_head=True (e.g. nav_drill_bc).
    env_dyn = getattr(agent, "env_dynamic_movement", None)
    dyn_head_on = bool(
        infer_dynamic_movement_from_head
        and (
            (int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)) == NUM_STANCE_ACTS_DYN)
            if env_dyn is None
            else bool(env_dyn)
        )
    )
    _resolve_tristate_flag(
        dynamic_movement,
        RULE_DYNAMIC_MOVEMENT,
        "dynamic_movement",
        head_on=dyn_head_on,
        default_on=False,
    )
    # Team Communication RFC v7 §6.9 / Slice 8b: bit 26 is default-ON in DEFAULT_RULE_FLAGS,
    # so auto-mode clears it for legacy checkpoints lacking comms_trained or saved bit 26
    # (unless the caller explicitly forced RULE_TEAM_COMMS via rule_flags_or).
    _resolve_tristate_flag(team_comms, RULE_TEAM_COMMS, "comms_trained", default_on=False)
    if (
        team_comms is None
        and (rule_flags_or & int(RULE_TEAM_COMMS)) == 0
        and (caller_rf_or & int(RULE_TEAM_COMMS)) == 0
    ):
        rule_flags_clear |= int(RULE_TEAM_COMMS)

    # Propagate explicit literal False for default-ON flags without a tri-state kwarg on
    # evaluate_checkpoint; unlike viewer/server.py (which also clears omitted keys), omitted keys
    # stay at DEFAULT_RULE_FLAGS for legacy checkpoints.
    raw_ckpt_realism = cfg.get("realism_rules_resolved")
    if raw_ckpt_realism is None:
        raw_ckpt_realism = cfg.get("realism_rules")
    if (
        raw_ckpt_realism is False
        and (raw_ckpt_rf_or & int(RULE_TACTICAL_REALISM)) == 0
        and (caller_rf_or & int(RULE_TACTICAL_REALISM)) == 0
    ):
        rule_flags_clear |= int(RULE_TACTICAL_REALISM)
    if (
        cfg.get("balanced_spawns") is False
        and (raw_ckpt_rf_or & int(RULE_BALANCED_SPAWNS)) == 0
        and (caller_rf_or & int(RULE_BALANCED_SPAWNS)) == 0
    ):
        rule_flags_clear |= int(RULE_BALANCED_SPAWNS)
    if legacy_defuse:
        rule_flags_or |= int(RULE_LEGACY_DEFUSE)
    if legacy_acoustics:
        rule_flags_or |= int(RULE_LEGACY_ACOUSTICS)
    if legacy_flash:
        rule_flags_or |= int(RULE_LEGACY_FLASH)
    # Intentionally match viewer/server.py (wants_he_grenades): literal cfg["he_grenades"] is False
    # clears RULE_HE_GRENADES even if raw_ckpt_rf_or contains the bit; caller overrides still win.
    if he_grenades is False:
        rule_flags_clear |= int(RULE_HE_GRENADES)
        explicit_rf_clear |= int(RULE_HE_GRENADES)
    elif he_grenades is True:
        rule_flags_clear &= ~int(RULE_HE_GRENADES)
        explicit_rf_clear &= ~int(RULE_HE_GRENADES)
    elif (
        cfg.get("he_grenades") is False
        and (caller_rf_or & int(RULE_HE_GRENADES)) == 0
    ):
        rule_flags_clear |= int(RULE_HE_GRENADES)
    if rule_flags_clear:
        rule_flags_or &= ~int(rule_flags_clear)
    resolved_rule_flags = (int(base_rule_flags) | int(rule_flags_or)) & ~int(rule_flags_clear)
    return ResolvedRuleFlags(
        resolved=int(resolved_rule_flags),
        rule_flags_or=int(rule_flags_or),
        rule_flags_clear=int(rule_flags_clear),
        explicit_rule_flags_clear=int(explicit_rf_clear),
    )
