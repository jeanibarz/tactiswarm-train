"""Single declarative capability table for ``TactiSwarmAgent`` ``use_*`` feature flags.

Drives unsupported-flag validation across ``bc_warmstart``, teacher distillation,
fine-aim alignment, and ``WorldReplayBank`` from one stdlib-only source of truth so
adding a new ``use_*`` flag to ``TactiSwarmAgent.config_dict()`` requires classifying
it once (enforced by ``tests/test_agent_capabilities.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PipelineName = Literal["bc_warmstart", "teacher", "fine_aim_align", "replay_bank", "eval_v2"]


@dataclass(frozen=True)
class AgentFlagCapability:
    """Threading support matrix for one ``TactiSwarmAgent`` ``use_*`` flag."""

    flag: str
    bc_warmstart: bool = True
    teacher: bool = True
    fine_aim_align: bool = True
    replay_bank: bool = True
    eval_v2: bool = True
    note: str = ""

    def supports(self, pipeline: PipelineName) -> bool:
        return bool(getattr(self, pipeline))


# Declaration covers every ``use_*`` key emitted by ``TactiSwarmAgent.config_dict()``.
# Keep ordering stable for exact tuple compatibility with existing tests.
AGENT_FLAG_CAPABILITIES: tuple[AgentFlagCapability, ...] = (
    AgentFlagCapability("use_jepa"),
    AgentFlagCapability("use_stance_mask"),
    AgentFlagCapability("use_nav_obs"),
    AgentFlagCapability("use_macro_mingru"),
    AgentFlagCapability("use_world_core"),
    AgentFlagCapability("use_spatial_wm"),
    AgentFlagCapability("use_local_geo_skip"),
    AgentFlagCapability("use_structured_rays"),
    AgentFlagCapability("use_move_mask"),
    AgentFlagCapability("use_dir_move_head"),
    AgentFlagCapability("use_armed_ego_compass"),
    AgentFlagCapability("use_armed_site_canon"),
    AgentFlagCapability("use_armed_site_mask"),
    AgentFlagCapability("use_unit_bearing_enc"),
    # Flags with pipeline-specific threading gaps (tuple order mirrors prior lists):
    AgentFlagCapability(
        "use_slam_obs",
        bc_warmstart=False,
        teacher=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_spatial_mem",
        bc_warmstart=False,
        teacher=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_revisit_mem",
        bc_warmstart=False,
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_grid_prop",
        bc_warmstart=False,
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_proprio_slip",
        bc_warmstart=False,
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_audio_stem",
        bc_warmstart=False,
        teacher=False,
    ),
    AgentFlagCapability(
        "use_pixel_stem",
        bc_warmstart=False,
        teacher=False,
    ),
    AgentFlagCapability(
        "use_macro_manager",
        bc_warmstart=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_macro_radio",
        bc_warmstart=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_vq_radio",
        bc_warmstart=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_static_map_obs",
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_match_brief",
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_dynamic_map_planner",
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_callout_head",
        teacher=False,
    ),
    AgentFlagCapability(
        "use_voice_film",
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_visual_cross_attn",
        teacher=False,
        note="fine_aim_align and replay_bank additionally reject standalone use_visual_cross_attn without use_pixel_stem=True.",
    ),
    AgentFlagCapability(
        "use_horizon_pyramid",
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_macro_counterfactual",
        teacher=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_aim_comp_move",
        teacher=False,
        replay_bank=False,
    ),
    AgentFlagCapability(
        "use_reload_head",
        teacher=False,
        replay_bank=False,
        note="Optional 3-way [AUTO, HOLD, RELOAD] head (#1447); act()/train.py PPO (#1453) + run_eval_suite + eval_v2 play_matchup/play_batched_matchups wired (#1452); diagnostic eval_v2 probes, viewer/server_controllers.py, and self-play opp seats remain AUTO-only.",
    ),
    AgentFlagCapability(
        "use_macro_option_film",
        bc_warmstart=False,
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
        note="Requires use_macro_manager=True; threaded in train.py and eval_v2 only.",
    ),
    AgentFlagCapability(
        "use_macro_move_film",
        bc_warmstart=False,
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
        note="Requires use_macro_manager=True; threaded in train.py and eval_v2 only.",
    ),
    AgentFlagCapability(
        "use_swm_sighting_mem",
        bc_warmstart=False,
        teacher=False,
        fine_aim_align=False,
        replay_bank=False,
        note="Requires use_spatial_wm=True; sighting grid threaded in train.py and eval_v2 only.",
    ),
)

AGENT_FLAG_CAPABILITY_BY_NAME: dict[str, AgentFlagCapability] = {
    cap.flag: cap for cap in AGENT_FLAG_CAPABILITIES
}


def unsupported_agent_flags(pipeline: PipelineName) -> tuple[str, ...]:
    """Return every registered ``use_*`` flag not supported by ``pipeline``."""
    return tuple(cap.flag for cap in AGENT_FLAG_CAPABILITIES if not cap.supports(pipeline))


def _ordered_unsupported(pipeline: PipelineName, preferred_order: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = unsupported_agent_flags(pipeline)
    if not preferred_order:
        return raw
    raw_set = set(raw)
    stale = sorted(set(preferred_order) - raw_set)
    if stale:
        raise ValueError(
            f"preferred_order for pipeline {pipeline!r} lists flags not marked unsupported: {stale}"
        )
    ordered = [flag for flag in preferred_order if flag in raw_set]
    seen = set(ordered)
    ordered.extend(flag for flag in raw if flag not in seen)
    return tuple(ordered)


BC_UNSUPPORTED_AGENT_FLAGS: tuple[str, ...] = unsupported_agent_flags("bc_warmstart")
UNSUPPORTED_TEACHER_FLAGS: tuple[str, ...] = _ordered_unsupported(
    "teacher",
    (
        "use_spatial_mem",
        "use_revisit_mem",
        "use_grid_prop",
        "use_proprio_slip",
        "use_pixel_stem",
        "use_audio_stem",
        "use_slam_obs",
        "use_static_map_obs",
        "use_match_brief",
        "use_dynamic_map_planner",
        "use_callout_head",
        "use_voice_film",
        "use_visual_cross_attn",
        "use_aim_comp_move",
        "use_macro_counterfactual",
    ),
)
UNSUPPORTED_FINE_AIM_ALIGN_FLAGS: tuple[str, ...] = _ordered_unsupported(
    "fine_aim_align",
    (
        "use_static_map_obs",
        "use_match_brief",
        "use_revisit_mem",
        "use_grid_prop",
        "use_proprio_slip",
        "use_dynamic_map_planner",
        "use_voice_film",
        "use_vq_radio",
        "use_macro_radio",
    ),
)
UNSUPPORTED_REPLAY_BANK_FLAGS: tuple[str, ...] = _ordered_unsupported(
    "replay_bank",
    (
        "use_slam_obs",
        "use_vq_radio",
        "use_static_map_obs",
        "use_match_brief",
        "use_proprio_slip",
        "use_spatial_mem",
        "use_revisit_mem",
        "use_grid_prop",
        "use_dynamic_map_planner",
        "use_horizon_pyramid",
        "use_macro_manager",
        "use_macro_radio",
        "use_aim_comp_move",
        "use_voice_film",
        "use_macro_counterfactual",
    ),
)
