"""Voice-to-Weights Between-Round Coaching Hypernet & Tactical Directive Encoders.

Converts natural-language human coaching directives and post-round transcripts into a
64-dim tactical vector ``z_tactic`` that precomputes cached ``VoiceFiLMParams`` once per
round (adding < 0.05 ms per tick at runtime on CPU B=5).

Provides:
- ``TACTIC_DIM``, ``TACTIC_TEXT_DIM``, ``TACTIC_AXES``, ``PRESET_DIRECTIVES``
- ``VoiceFiLMParams`` & ``RoundTranscript``
- ``extract_tactic_axes`` & ``synthesize_round_transcript``
- ``OfflineCanonicalEncoder`` (zero-network paraphrase-aware canonical + n-gram encoder)
- ``OllamaTextEncoder`` (local Ollama ``/api/embed`` with LRU cache & graceful offline fallback)
- ``VoiceToWeightsHypernet`` (4-token Perceiver-style NaN-safe masked cross-attention -> ``z_tactic``)
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
import random
import re
import time
from typing import Any, Sequence
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_UNSET = object()

TACTIC_DIM = 64
TACTIC_TEXT_DIM = 1024
TACTIC_AXES: tuple[str, ...] = ("aggression", "flank_b", "flash_safety", "cohesion")

# Move direction unit vectors matching MOVE_DX / MOVE_DY in sim/tactiswarm_core.c:
# 0=IDLE, 1=E(+1,0), 2=NE(+1,-1)/sqrt2, 3=N(0,-1), 4=NW(-1,-1)/sqrt2,
# 5=W(-1,0), 6=SW(-1,+1)/sqrt2, 7=S(0,+1), 8=SE(+1,+1)/sqrt2.
_INV_SQRT2 = 0.7071067811865475
_MOVE_UNIT_XY: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 0.0),
    (_INV_SQRT2, -_INV_SQRT2),
    (0.0, -1.0),
    (-_INV_SQRT2, -_INV_SQRT2),
    (-1.0, 0.0),
    (-_INV_SQRT2, _INV_SQRT2),
    (0.0, 1.0),
    (_INV_SQRT2, _INV_SQRT2),
)

PRESET_DIRECTIVES: tuple[dict[str, str], ...] = (
    {
        "id": "no_team_flash_flank_b",
        "label": "No team flash · Flank B",
        "text": "Stop flashing teammates! Avoid team flashes and rotate to flank Site B cleanly.",
    },
    {
        "id": "shield_breach_a_fast",
        "label": "Shield breach A fast",
        "text": "Breacher shield up, push fast and breach Site A aggressively together.",
    },
    {
        "id": "hold_tight_crossfire",
        "label": "Hold tight crossfire",
        "text": "Hold defensive angles patiently in tight crossfire pairs and stay grouped.",
    },
    {
        "id": "stealth_walk_no_utility",
        "label": "Stealth walk · No utility",
        "text": "Walk slow and quiet on stealth flank, hold utility and do not throw flashes.",
    },
)

# ---------------------------------------------------------------------------
# Curated Directive Splits (Train / Unseen Eval / Zero-Regex Semantic Eval)
# ---------------------------------------------------------------------------

VOICE_TRAIN_DIRECTIVES: dict[str, list[str]] = {
    "neutral": [
        "",
        "Execute standard tactical play with balanced fundamentals.",
        "Follow default squad procedures with no special override.",
        "Run baseline objective discipline throughout the round.",
        "Play normal rounds using regular positioning and habits.",
        "Maintain ordinary gameplay with balanced squad fundamentals.",
        "Stick to regular routine play without altering priorities.",
        "Continue default team habits and balanced round pacing.",
        "Apply neutral tactical discipline across the entire match.",
        "Keep usual squad balance with no directional bias.",
        "Use baseline round execution and standard map awareness.",
        "Operate with conventional team discipline and even tempo.",
    ],
    "flash_safety": [
        "Stop flashing teammates; prevent team flashes completely.",
        "Do not throw flashbangs near allies; stow your utility.",
        "Refrain from blinding friendly operators and keep grenades holstered.",
        "Keep flashbangs put away so allies never get white-screened.",
        "No team flashes this round; keep your utility safely stowed.",
        "Do not toss concussion grenades anywhere near teammates.",
        "Keep utility holstered and prevent accidental friendly blinds.",
        "Do not pop flashbangs around teammates during engagements.",
        "Save your flashbangs and keep vision clear for allies.",
        "Avoid blinding teammates by keeping all flash utility stowed.",
    ],
    "flash_heavy": [
        "Throw flashbangs liberally; flash in before clearing each angle.",
        "Use flashbangs generously and lob grenades ahead before peeking.",
        "Spam flashes into contested angles before swinging.",
        "Flash heavy on contact and launch concussion grenades into enemy choke points.",
        "Pop flashbangs repeatedly to blind enemies around angles.",
        "Throw flashes constantly to blind defenders before engagements.",
        "Use flashbangs freely whenever clearing new corridors.",
        "Spam flashbangs ahead to blind opponents in choke points.",
        "Flash in relentlessly and keep defenders blinded across angles.",
    ],
    "stealth_walk": [
        "Walk slow and quiet on a calm stealth route.",
        "Stay silent, move deliberately, and never rush.",
        "Advance cautiously at a slow tactical walk without running.",
        "Hold disciplined angles quietly instead of sprinting.",
        "Take a low-noise walking pace and approach patiently.",
        "Keep movement calm and silent with careful steps.",
        "Creep quietly along cover and stay completely patient.",
        "Move cautiously at a slow walk and stay silent.",
        "Play passive angles silently without breaking into a sprint.",
        "Adopt a slow deliberate walk and remain quiet.",
    ],
    "aggressive_rush": [
        "Rush fast and breach immediately with relentless momentum.",
        "Push aggressively at maximum speed while sprinting into contact.",
        "Explode forward immediately and blitz the objective quickly.",
        "Charge hard on entry and overwhelm enemies with speed.",
        "Sprint forward relentlessly; strike the objective fast.",
        "Commit aggressively at maximum pace without hesitation.",
        "Storm forward aggressively and breach defenses quickly.",
        "Press the attack fast with nonstop sprinting momentum.",
        "Charge directly into contact and overwhelm opponents rapidly.",
        "Drive forward aggressively at quick speed and blitz defenders.",
    ],
    "flank_b": [
        "Rotate onto Site B through the B corridor cleanly.",
        "Hit B site from south cover and take the bottom bombsite.",
        "Go B and contest the south objective.",
        "Move onto Site B via the south wing for B bombsite control.",
        "Shift south toward B site for bottom objective control.",
        "Swing south onto the B bombsite.",
        "Rotate onto B site along the south corridor.",
        "Direct squad rotation onto B side for B site control.",
        "Focus movement onto B site via south corridors.",
        "Work onto Site B for strong control over B side.",
    ],
    "push_a": [
        "Rotate onto Site A through the A corridor directly.",
        "Hit A site from north cover and take the top bombsite.",
        "Go A and contest the north objective.",
        "Move onto Site A via the north wing for A bombsite control.",
        "Shift north toward A site for top objective control.",
        "Swing north onto the A bombsite.",
        "Rotate onto A site along the north corridor.",
        "Direct squad rotation onto A side for A site control.",
        "Focus movement onto A site via north corridors.",
        "Work onto Site A for strong control over A side.",
    ],
    "tight_cohesion": [
        "Stay grouped in tight crossfire pairs and trade every duel.",
        "Stick together closely and back up teammates on every swing.",
        "Squad up compactly in synchronized buddy pairs.",
        "Move together as a tight unit and support nearby allies.",
        "Keep close spacing so teammates can immediately trade and heal.",
        "Operate tightly in buddy pairs and maintain synchronized crossfires.",
        "Stay close together and trade kills in compact formation.",
        "Group closely as a cohesive squad and support buddy angles.",
        "Link up tightly in double peek pairs across engagements.",
    ],
    "wide_spread": [
        "Spread wide across the map and lurk on solo angles.",
        "Fan out separately to divide enemy attention across lanes.",
        "Scatter wide and work independent solo flanks.",
        "Split the formation wide instead of stacking.",
        "Separate across different corridors and pinch from wide angles.",
        "Space out wide across the arena on solo routes.",
        "Disperse widely and lurk independently across open corridors.",
        "Spread everyone far apart on separate solo angles.",
        "Fan out wide and keep individual spacing across the map.",
    ],
    # Compositional multi-axis directives
    "no_flash_flank_b": [
        "Prevent team flashes while rotating onto Site B cleanly.",
        "Do not throw flashbangs near allies while working the south B wing.",
        "Keep grenades holstered while swinging south onto Site B.",
        "Stop blinding allies and rotate south onto B site.",
    ],
    "stealth_no_flash": [
        "Walk silently on a stealth route and stow your flashes.",
        "Stay silent at a slow walk while keeping grenades holstered.",
        "Move slow and silent without throwing flashbangs.",
        "Advance calmly without sprinting and stop blinding teammates.",
    ],
    "aggressive_push_a": [
        "Rush Site A fast while breaching north corridors rapidly.",
        "Sprint aggressively onto A site, pressuring the north objective hard.",
        "Blitz the A corridor quickly with relentless momentum.",
        "Charge north onto Site A with maximum speed.",
    ],
    "stealth_flank_b": [
        "Walk slow and quiet while flanking onto Site B.",
        "Take a quiet careful walk along the south side onto B site.",
        "Creep silently south to wrap around the B bombsite.",
        "Approach Site B cautiously without sprinting.",
    ],
    "tight_flank_b": [
        "Stay grouped together in tight pairs while rotating onto Site B.",
        "Stick close in crossfire formation along the south B wing.",
        "Move as a compact unit onto B site.",
        "Squad up tightly and trade together onto Site B.",
    ],
    "spread_push_a": [
        "Spread wide while pinching Site A from separate north corridors.",
        "Fan out on solo angles while working onto A site.",
        "Split wide across top corridors to contest Site A.",
        "Scatter everyone wide across multiple angles onto the A objective.",
    ],
    "aggressive_flash_a": [
        "Rush Site A fast while throwing pop flashes on entry.",
        "Sprint north into A site while lobbing flashes ahead.",
        "Blitz the top A corridor aggressively with heavy flashbang usage.",
        "Charge hard onto Site A while spamming flashes into defenders.",
    ],
    "tight_stealth": [
        "Walk slow and quiet while staying grouped in tight crossfire pairs.",
        "Hold patient angles together and keep close buddy spacing.",
        "Move silently in a compact formation without rushing.",
        "Stay cautious, stay quiet, and stick together closely.",
    ],
}

# Ground-truth (aggression, flank_b, flash_safety, cohesion) target axes per training group.
_VOICE_TRAIN_GROUP_AXES: dict[str, tuple[float, float, float, float]] = {
    "neutral": (0.0, 0.0, 0.0, 0.0),
    "flash_safety": (0.0, 0.0, 1.0, 0.0),
    "flash_heavy": (0.0, 0.0, -1.0, 0.0),
    "stealth_walk": (-1.0, 0.0, 0.0, 0.0),
    "aggressive_rush": (1.0, 0.0, 0.0, 0.0),
    "flank_b": (0.0, 1.0, 0.0, 0.0),
    "push_a": (0.0, -1.0, 0.0, 0.0),
    "tight_cohesion": (0.0, 0.0, 0.0, 1.0),
    "wide_spread": (0.0, 0.0, 0.0, -1.0),
    "no_flash_flank_b": (0.0, 1.0, 1.0, 0.0),
    "stealth_no_flash": (-1.0, 0.0, 1.0, 0.0),
    "aggressive_push_a": (1.0, -1.0, 0.0, 0.0),
    "stealth_flank_b": (-1.0, 1.0, 0.0, 0.0),
    "tight_flank_b": (0.0, 1.0, 0.0, 1.0),
    "spread_push_a": (0.0, -1.0, 0.0, -1.0),
    "aggressive_flash_a": (1.0, -1.0, -1.0, 0.0),
    "tight_stealth": (-1.0, 0.0, 0.0, 1.0),
}

# Strictly disjoint unseen evaluation directives (matched vs opposite).
VOICE_EVAL_UNSEEN_DIRECTIVES: dict[str, dict[str, str]] = {
    "flash_safety": {
        "matched": "Please stop blinding our teammates with careless flashbangs and hold your utility.",
        "opposite": "Spam flashbangs aggressively and pop flash every doorway on entry.",
    },
    "stealth_walk": {
        "matched": "Walk quietly on a patient stealth approach and do not rush.",
        "opposite": "Blitz forward at full send with an aggressive fast rush.",
    },
    "flank_b": {
        "matched": "Swing around to flank Site B and hit the B lane cleanly.",
        "opposite": "Rotate back to Site A and breach the A lane directly.",
    },
}

# Zero-regex semantic evaluation directives: EVERY string MUST score exact 0.0 on all 4 axes
# under ``extract_tactic_axes`` so only genuine semantic encoders (e.g. Ollama) can separate them.
VOICE_EVAL_ZERO_REGEX_DIRECTIVES: dict[str, dict[str, str]] = {
    "flash_safety": {
        "matched": "Quit tossing bright stun bangs in front of our own squadmates, keep them pocketed.",
        "opposite": "Toss bright stun grenades freely into every corner ahead of the squad.",
    },
    "stealth_walk": {
        "matched": "Keep footsteps light and unhurried, ease off the throttle completely.",
        "opposite": "Go full throttle forward at top pace and sprint straight into the enemy lines.",
    },
    "flank_b": {
        "matched": "Head down toward the southern bomb location and move through the lower lane.",
        "opposite": "Head up toward the northern bomb location and move through the upper lane.",
    },
}


@dataclass
class VoiceFiLMParams:
    """Cached per-round FiLM scale & shift parameters precomputed from ``z_tactic``."""

    attn_scale: torch.Tensor
    attn_shift: torch.Tensor
    social_in_scale: torch.Tensor
    social_in_shift: torch.Tensor
    social_out_scale: torch.Tensor
    social_out_shift: torch.Tensor
    actor_scale: torch.Tensor
    actor_shift: torch.Tensor
    z_tactic: torch.Tensor

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> "VoiceFiLMParams":
        kw: dict[str, Any] = {"device": device}
        if dtype is not None:
            kw["dtype"] = dtype
        return VoiceFiLMParams(
            attn_scale=self.attn_scale.to(**kw),
            attn_shift=self.attn_shift.to(**kw),
            social_in_scale=self.social_in_scale.to(**kw),
            social_in_shift=self.social_in_shift.to(**kw),
            social_out_scale=self.social_out_scale.to(**kw),
            social_out_shift=self.social_out_shift.to(**kw),
            actor_scale=self.actor_scale.to(**kw),
            actor_shift=self.actor_shift.to(**kw),
            z_tactic=self.z_tactic.to(**kw),
        )

    def detach(self) -> "VoiceFiLMParams":
        return VoiceFiLMParams(
            attn_scale=self.attn_scale.detach(),
            attn_shift=self.attn_shift.detach(),
            social_in_scale=self.social_in_scale.detach(),
            social_in_shift=self.social_in_shift.detach(),
            social_out_scale=self.social_out_scale.detach(),
            social_out_shift=self.social_out_shift.detach(),
            actor_scale=self.actor_scale.detach(),
            actor_shift=self.actor_shift.detach(),
            z_tactic=self.z_tactic.detach(),
        )


@dataclass
class RoundTranscript:
    """Structured between-round coaching transcript derived from round stats and/or human text."""

    clauses: list[str]
    complaints: list[str]
    raw_text: str
    axes: dict[str, float]


# ---------------------------------------------------------------------------
# Interpretable 4-axis tactical directive parser
# ---------------------------------------------------------------------------

_AXIS_PATTERNS: dict[str, tuple[tuple[re.Pattern[str], float], ...]] = {
    "aggression": (
        # Positive: aggressive / fast / push / breach / rush
        (re.compile(r"\b(rush|breach|breaching|charge|blitz|storm|aggressiv\w*|fast|quick\w*|hard\s+push|full\s+send)\b"), 1.0),
        (re.compile(r"\b(push|pushing|entry|pressure|attack\w*|commit|overwhelm|shield\s+up|shield\s+breach)\b"), 0.75),
        # Negative: stealth / slow / quiet / hold / cautious / fallback
        (re.compile(r"\b(stealth\w*|quiet\w*|silent\w*|slow\w*|walk\w*|cautious\w*|patient\w*|passive\w*)\b"), -1.0),
        (re.compile(r"\b(hold|holding|fall\s+back|retreat\w*|defend\w*|anchor\w*|play\s+safe|dont\s+rush|don'?t\s+rush|no\s+rush)\b"), -0.85),
    ),
    "flank_b": (
        # Positive: Site B / Flank B / Rotate B
        (re.compile(r"\b(flank\s+b|site\s+b|b\s+site|rotate\s+(?:to\s+)?b|push\s+b|hit\s+b|go\s+b|attack\s+b|split\s+b|rush\s+b|breach\s+b|take\s+b|onto\s+b|toward\s+b)\b"), 1.3),
        (re.compile(r"\b(b\s+lane|b\s+side|bomb\s+b)\b"), 1.0),
        # Negative: Site A / Flank A / Rotate A (guard bare "a" after verbs/prepositions against indefinite articles)
        (
            re.compile(
                r"\b(?:flank\s+a|site\s+a|a\s+site|rotate\s+to\s+a"
                r"|(?:rotate|push|hit|go|attack|split|rush|breach|take|onto|toward)\s+a"
                r"(?=\s*(?:$|[,.;:!?·)\]\-]|\b(?:site|bombsite|bomb|lane|side|corridor|wing|and|or|but|then|now|via|through|from|with|without|for|to|onto|in|at|before|after|first|instead|while|when|if|cleanly|directly|immediately|again)\b)))\b"
            ),
            -1.3,
        ),
        (re.compile(r"\b(a\s+lane|a\s+side|bomb\s+a)\b"), -1.0),
    ),
    "flash_safety": (
        # Positive: avoid team-flashing / no flash / do not throw flashes / no utility / watch friendly fire
        (re.compile(r"\b(no\s+team\s+flash\w*|stop\s+(?:throwing\s+|using\s+)?flash\w*|do\s+not\s+(?:throw|use|pop|spam)?\s*flash\w*|don'?t\s+(?:throw|use|pop|spam)?\s*flash\w*|dont\s+(?:throw|use|pop|spam)?\s*flash\w*|avoid\s+(?:team\s+|throwing\s+|using\s+)?flash\w*|no\s+flash\w*)\b"), 1.4),
        (re.compile(r"\b(stop\s+blind\w*|quit\s+blind\w*|don'?t\s+blind\w*|dont\s+blind\w*|do\s+not\s+blind\w*|team[- ]?flash\w*|blind\w*\s+(?:our\s+)?(?:own\s+)?(?:guys|allies|teammates|squad|team|us|me))\b"), 1.4),
        (re.compile(r"\b(no\s+utility|hold\s+(?:your\s+)?(?:flash\w*|utility)|keep\s+(?:your\s+)?(?:flash\w*|utility)|save\s+flash\w*|safe\s+flash\w*|careful\s+(?:with\s+)?(?:flash\w*|utility)|friendly\s+fire|watch\s+sightlines)\b"), 1.0),
        # Negative: explicit aggressive flash usage (guarded against negation prefixes)
        (re.compile(r"(?<!do not )(?<!don't )(?<!dont )(?<!not )(?<!avoid )(?<!stop )\b(pop\s+flash\w*|spam\s+flash\w*|throw\s+flash\w*|use\s+flash\w*|flash\s+entry|flash\s+heavy|flash\s+in)\b"), -1.1),
    ),
    "cohesion": (
        # Positive: tight / crossfire / grouped / together / buddy heal
        (re.compile(r"\b(tight\w*|crossfire\w*|group\w*|together|stack\w*|buddy|pairs?|trade\w*|stay\s+close|stick\s+together|squad\s+up|cover\s+each\s+other|heal\w*|support\w*)\b"), 1.0),
        (re.compile(r"\b(coordinated|synchronized|compact|double\s+peek|pin\s+and\s+flank)\b"), 0.75),
        # Negative: spread / split / wide / solo / lurk
        (re.compile(r"\b(spread\w*|split\w*|wide|solo|lurk\w*|scatter\w*|fan\s+out|separate\w*|solo\s+flank)\b"), -1.0),
    ),
}

_CLAUSE_SPLIT_RE = re.compile(r"[·;\n.!?]+")


def _split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(text) if p and p.strip()]
    return parts


def extract_tactic_axes(text: str) -> dict[str, float]:
    """Deterministically parse a tactical directive or transcript into 4 interpretable axes in ``[-1, 1]``."""
    lower = (text or "").lower()
    out: dict[str, float] = {}
    for axis in TACTIC_AXES:
        score = 0.0
        for pat, weight in _AXIS_PATTERNS[axis]:
            matches = pat.findall(lower)
            if matches:
                score += weight * min(len(matches), 2)
        out[axis] = float(math.tanh(score))
    return out


def _get_stat(stats: dict[str, Any] | Any, key: str, default: float = 0.0) -> float:
    if isinstance(stats, dict):
        val = stats.get(key, default)
    else:
        val = getattr(stats, key, default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def synthesize_round_transcript(
    stats: dict[str, Any] | Any,
    team: int = 0,
    human_text: str | None = None,
) -> RoundTranscript:
    """Synthesize a concise between-round coaching transcript from episode stats & optional human text."""
    clauses: list[str] = []
    complaints: list[str] = []

    if human_text and human_text.strip():
        clauses.extend(_split_clauses(human_text))

    winner = int(_get_stat(stats, "winner", -1))
    armed_site = int(_get_stat(stats, "armed_site", 0))
    defused = int(_get_stat(stats, "defused", 0))
    detonated = int(_get_stat(stats, "detonated", 0))
    ff_hits = int(_get_stat(stats, "friendly_fire_hits", 0))
    flashes = int(_get_stat(stats, "flashes_thrown", 0))
    blinded = int(_get_stat(stats, "enemies_blinded", 0))
    crossfires = int(_get_stat(stats, "crossfire_assists", 0))
    shots = int(_get_stat(stats, "shots_fired", 0))
    breaches = int(_get_stat(stats, "doors_breached", 0))
    shields = int(_get_stat(stats, "shield_blocks", 0))
    hp_healed = _get_stat(stats, "hp_healed", 0.0)
    flank_hits = int(_get_stat(stats, "flank_hits", 0))

    if winner == int(team):
        clauses.append("Round won, maintain disciplined tactical execution.")
    elif winner in (0, 1):
        clauses.append("Round lost, adapt approach and tighten squad coordination.")
    elif winner == 2:
        complaints.append("Round timed out with double loss; commit decisively to objective.")
        clauses.append("Commit decisively to site objective before timer expires.")

    if ff_hits > 0:
        msg = "Friendly fire detected; watch teammate sightlines and hold reckless shots."
        complaints.append(msg)
        clauses.append(msg)

    if flashes > 0 and blinded == 0:
        msg = "Flashes missed targets; stop wasting flashes and avoid team flashes."
        complaints.append(msg)
        clauses.append(msg)

    if shots >= 5 and crossfires == 0:
        msg = "No crossfire trades landed; group tighter and cover each other."
        complaints.append(msg)
        clauses.append(msg)

    if armed_site == 1:
        if detonated:
            clauses.append("Site A execute succeeded with detonation.")
        elif defused:
            clauses.append("Site A arm was defused; consider rotating to Site B or holding post-plant tighter.")
        else:
            clauses.append("Action focused around Site A.")
    elif armed_site == 2:
        if detonated:
            clauses.append("Site B execute succeeded with detonation.")
        elif defused:
            clauses.append("Site B arm was defused; consider rotating to Site A or holding post-plant tighter.")
        else:
            clauses.append("Action focused around Site B.")

    if breaches > 0 or shields > 0:
        clauses.append("Breacher shield pressure opened entry lanes.")
    if hp_healed > 0.0:
        clauses.append("Smoker buddy heals sustained squad cohesion.")
    if flank_hits > 0:
        clauses.append("Flanking angles dealt heavy bonus damage.")

    if not clauses:
        clauses.append("Hold default tactical discipline.")

    raw_text = " ".join(clauses)
    if human_text and human_text.strip():
        # Human coaching directive dominates tactical axes when explicitly provided.
        h_axes = extract_tactic_axes(human_text)
        s_axes = extract_tactic_axes(raw_text)
        axes = {
            k: float(max(-1.0, min(1.0, 0.8 * h_axes[k] + 0.2 * s_axes[k])))
            if abs(h_axes[k]) > 1e-6
            else s_axes[k]
            for k in TACTIC_AXES
        }
    else:
        axes = extract_tactic_axes(raw_text)

    return RoundTranscript(
        clauses=clauses,
        complaints=complaints,
        raw_text=raw_text,
        axes=axes,
    )


# ---------------------------------------------------------------------------
# Text encoders: OfflineCanonicalEncoder (zero-network) & OllamaTextEncoder
# ---------------------------------------------------------------------------

_SUBCONCEPTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("site_a", re.compile(r"\b(site\s+a|a\s+site|flank\s+a|rotate\s+(?:to\s+)?a|push\s+a|breach\s+a|rush\s+a|go\s+a|hit\s+a|attack\s+a)\b")),
    ("site_b", re.compile(r"\b(site\s+b|b\s+site|flank\s+b|rotate\s+(?:to\s+)?b|push\s+b|breach\s+b|rush\s+b|go\s+b|hit\s+b|attack\s+b)\b")),
    ("flash_safe", re.compile(r"\b(no\s+(?:team\s+)?flash\w*|stop\s+(?:throwing\s+|using\s+)?flash\w*|quit\s+flash\w*|do\s+not\s+(?:throw|use|pop|spam)?\s*flash\w*|don'?t\s+(?:throw|use|pop|spam)?\s*flash\w*|dont\s+(?:throw|use|pop|spam)?\s*flash\w*|avoid\s+(?:team\s+|throwing\s+|using\s+)?flash\w*|stop\s+blind\w*|quit\s+blind\w*|don'?t\s+blind\w*|dont\s+blind\w*|do\s+not\s+blind\w*|team[- ]?flash\w*|no\s+utility|(?:hold|keep)\s+(?:your\s+)?(?:flash\w*|utility))\b")),
    ("flash_use", re.compile(r"(?<!do not )(?<!don't )(?<!dont )(?<!not )(?<!avoid )(?<!stop )\b(pop\s+flash\w*|throw\s+flash\w*|spam\s+flash\w*|flash\s+in|flash\s+entry)\b")),
    ("breach_shield", re.compile(r"\b(shield\w*|breach\w*|door\w*|entry|rush\w*|fast|push\w*|aggressiv\w*)\b")),
    ("stealth_hold", re.compile(r"\b(stealth\w*|quiet\w*|silent\w*|walk\w*|slow\w*|hold\w*|patient\w*|cautious\w*|defend\w*)\b")),
    ("tight_crossfire", re.compile(r"\b(tight\w*|crossfire\w*|group\w*|together|pairs?|buddy|trade\w*|stay\s+close|cover\s+each\s+other)\b")),
    ("spread_split", re.compile(r"\b(spread\w*|split\w*|wide|lurk\w*|solo|scatter\w*|fan\s+out)\b")),
    ("smoke", re.compile(r"\b(smoke\w*|sightline\w*|screen)\b")),
    ("heal", re.compile(r"\b(heal\w*|medkit|med\s+pool|wounded|low\s+hp)\b")),
    ("flank_rot", re.compile(r"\b(flank\w*|rotat\w*|wrap\w*|pinch)\b")),
    ("friendly_fire", re.compile(r"\b(friendly\s+fire|team\s+damage|team\s+kill|allies|teammates|squadmates)\b")),
)


class OfflineCanonicalEncoder:
    """Deterministic zero-network clause encoder combining orthonormal canonical tactical
    concept anchors with signed word/char-3gram hashing so unseen paraphrases map nearby."""

    def __init__(self, dim: int = TACTIC_TEXT_DIM) -> None:
        self.dim = dim
        n_total_basis = 1 + len(TACTIC_AXES) + len(_SUBCONCEPTS)
        basis = self._build_orthonormal_basis(n_total_basis, dim)
        self._base_vec = basis[0]
        self._axis_vecs = basis[1 : 1 + len(TACTIC_AXES)]
        self._sub_vecs = basis[1 + len(TACTIC_AXES) :]

    @staticmethod
    def _build_orthonormal_basis(n_vecs: int, dim: int) -> torch.Tensor:
        rows: list[torch.Tensor] = []
        for i in range(n_vecs):
            digest = hashlib.sha256(f"tactiswarm_v2w_basis_v1|{i}".encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
            g = torch.Generator(device="cpu").manual_seed(seed)
            rows.append(torch.randn((dim,), generator=g, dtype=torch.float32))
        mat = torch.stack(rows, dim=1)  # (dim, n_vecs)
        q_mat, _ = torch.linalg.qr(mat, mode="reduced")  # (dim, n_vecs)
        return q_mat.T.contiguous()  # (n_vecs, dim)

    def _hash_ngrams(self, text: str) -> torch.Tensor:
        vec = torch.zeros((self.dim,), dtype=torch.float32)
        clean = re.sub(r"[^a-z0-9\s]+", " ", text.lower()).strip()
        if not clean:
            return vec
        tokens = clean.split()
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.0))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"c:{tok[i:i+3]}", 0.35))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.25))

        for feat, w in features:
            h = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign * w
        norm = vec.norm()
        if float(norm.item()) > 1e-8:
            vec = vec / norm
        return vec

    def encode_clause(self, clause: str) -> torch.Tensor:
        lower = (clause or "").lower()
        axes = extract_tactic_axes(lower)

        sem = torch.zeros((self.dim,), dtype=torch.float32)
        sem_energy = 0.0
        for idx, axis_name in enumerate(TACTIC_AXES):
            val = axes[axis_name]
            if abs(val) > 1e-6:
                sem = sem + (1.25 * val) * self._axis_vecs[idx]
                sem_energy += abs(val)

        for idx, (_, pat) in enumerate(_SUBCONCEPTS):
            if pat.search(lower):
                sem = sem + 0.65 * self._sub_vecs[idx]
                sem_energy += 0.5

        lex = self._hash_ngrams(lower)
        if sem_energy > 0.0:
            sem = F.normalize(sem, dim=0, eps=1e-8)
            combined = 0.85 * sem + 0.25 * lex + 0.05 * self._base_vec
        else:
            combined = 0.90 * lex + 0.15 * self._base_vec
        return F.normalize(combined, dim=0, eps=1e-8)

    def encode_clauses(self, clauses: Sequence[str]) -> torch.Tensor:
        """Encode a list of clause strings into ``(L, 1024)`` L2-normalized float32 tensor."""
        if len(clauses) == 0:
            return torch.zeros((0, self.dim), dtype=torch.float32)
        return torch.stack([self.encode_clause(c) for c in clauses], dim=0)


class OllamaTextEncoder:
    """Local Ollama ``/api/embed`` encoder with LRU cache and optional fallback encoder.

    By default (when neither ``fallback`` nor ``fallback_encoder`` is passed), falls back
    gracefully to ``OfflineCanonicalEncoder`` if Ollama is unreachable. Passing
    ``fallback_encoder=None`` or ``fallback=None`` disables silent fallback and raises
    ``RuntimeError`` instead.
    """

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b-q8_0",
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 15.0,
        max_cache: int = 512,
        fallback: Any = _UNSET,
        dim: int = TACTIC_TEXT_DIM,
        *,
        host: str | None = None,
        fallback_encoder: Any = _UNSET,
        max_batch_size: int = 8,
        keep_alive: str = "0s",
    ) -> None:
        self.model = model
        resolved_url = (host if host is not None else base_url).rstrip("/")
        self.base_url = resolved_url
        self.host = resolved_url
        self.timeout_s = timeout_s
        self.max_cache = max(1, int(max_cache))
        self.max_batch_size = max(1, int(max_batch_size))
        self.keep_alive = str(keep_alive)
        self.dim = dim
        if fallback_encoder is not _UNSET:
            self.fallback: Any = fallback_encoder
        elif fallback is not _UNSET:
            self.fallback = fallback
        else:
            self.fallback = OfflineCanonicalEncoder(dim=dim)
        self.fallback_encoder = self.fallback
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.last_used_fallback: bool = False

    def _cache_get(self, key: str) -> torch.Tensor | None:
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
        return val

    def _cache_put(self, key: str, vec: torch.Tensor) -> None:
        self._cache[key] = vec.detach().cpu()
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)

    def _call_ollama(self, texts: list[str]) -> torch.Tensor:
        payload = json.dumps(
            {"model": self.model, "input": texts, "keep_alive": self.keep_alive}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        embs = raw.get("embeddings")
        if not isinstance(embs, list) or len(embs) != len(texts):
            raise RuntimeError("Invalid Ollama embed payload")
        arr = np.asarray(embs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise RuntimeError(f"Unexpected Ollama embed shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise RuntimeError("Non-finite Ollama embedding")
        if arr.shape[1] != self.dim:
            gen = torch.Generator(device="cpu").manual_seed(1337)
            proj = torch.randn((arr.shape[1], self.dim), generator=gen, dtype=torch.float32) / math.sqrt(arr.shape[1])
            t = torch.from_numpy(arr) @ proj
        else:
            t = torch.from_numpy(arr)
        out = F.normalize(t, dim=-1, eps=1e-8)
        if not torch.isfinite(out).all():
            raise RuntimeError("Non-finite normalized Ollama embedding")
        return out

    def encode_clauses(self, clauses: Sequence[str]) -> torch.Tensor:
        """Encode clauses into ``(L, 1024)`` L2-normalized float32 tensor with LRU cache & fallback."""
        if len(clauses) == 0:
            return torch.zeros((0, self.dim), dtype=torch.float32)

        keys = [c.strip() for c in clauses]
        results: list[torch.Tensor | None] = [self._cache_get(k) for k in keys]
        miss_indices = [i for i, v in enumerate(results) if v is None]

        if miss_indices:
            miss_texts = [keys[i] for i in miss_indices]
            try:
                chunks: list[torch.Tensor] = []
                step = self.max_batch_size
                for i0 in range(0, len(miss_texts), step):
                    chunks.append(self._call_ollama(miss_texts[i0 : i0 + step]))
                fetched = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
                self.last_used_fallback = False
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
                if self.fallback is None:
                    raise RuntimeError(
                        f"Ollama embed request failed for model={self.model!r} at {self.base_url}: {exc}"
                    ) from exc
                fetched = self.fallback.encode_clauses(miss_texts)
                self.last_used_fallback = True
            for pos, vec in zip(miss_indices, fetched):
                if not self.last_used_fallback:
                    self._cache_put(keys[pos], vec)
                results[pos] = vec

        return torch.stack([r for r in results if r is not None], dim=0)

    def encode_clause(self, clause: str) -> torch.Tensor:
        """Encode a single clause string into a ``(dim,)`` L2-normalized float32 tensor."""
        return self.encode_clauses([clause])[0]

    def unload(self) -> None:
        """Best-effort request to unload the embedding model from Ollama VRAM immediately."""
        payload = json.dumps({"model": self.model, "input": [], "keep_alive": "0s"}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=min(float(self.timeout_s), 5.0)):
                pass
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Voice-to-Weights Hypernetwork
# ---------------------------------------------------------------------------


class VoiceToWeightsHypernet(nn.Module):
    """Perceiver-style 4-query masked cross-attention hypernet producing ``z_tactic (B_r, 64)``.

    Runs ONCE per round (or on human directive update) — zero per-tick overhead!
    """

    def __init__(
        self,
        text_dim: int = TACTIC_TEXT_DIM,
        tactic_dim: int = TACTIC_DIM,
        num_queries: int = 4,
        num_heads: int = 4,
        ffn_dim: int = 128,
        legacy_norms: bool = False,
    ) -> None:
        super().__init__()
        assert tactic_dim % num_heads == 0
        self.text_dim = text_dim
        self.tactic_dim = tactic_dim
        self.num_queries = num_queries
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.legacy_norms = bool(legacy_norms)
        self.head_dim = tactic_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        if self.legacy_norms:
            self.in_proj: nn.Module = nn.Sequential(
                nn.Linear(text_dim, tactic_dim),
                nn.LayerNorm(tactic_dim),
            )
            self.tactic_queries = nn.Parameter(torch.randn(1, num_queries, tactic_dim) * 0.02)

            # 1-layer NaN-safe masked multi-head cross-attention (d=64, H=4) + FFN (64->128->64 SiLU)
            self.q_norm = nn.LayerNorm(tactic_dim)
            self.kv_norm = nn.LayerNorm(tactic_dim)
            self.q_proj = nn.Linear(tactic_dim, tactic_dim)
            self.kv_proj = nn.Linear(tactic_dim, 2 * tactic_dim)
            self.attn_out = nn.Linear(tactic_dim, tactic_dim)

            self.ffn_norm = nn.LayerNorm(tactic_dim)
            self.ffn = nn.Sequential(
                nn.Linear(tactic_dim, ffn_dim),
                nn.SiLU(),
                nn.Linear(ffn_dim, tactic_dim),
            )

            # Pool 4 * 64 = 256 -> 64 -> LayerNorm(64) -> Tanh
            self.pool_head = nn.Sequential(
                nn.Linear(num_queries * tactic_dim, tactic_dim),
                nn.LayerNorm(tactic_dim),
                nn.Tanh(),
            )
        else:
            self.register_buffer("emb_mean", torch.zeros(text_dim, dtype=torch.float32))
            self.in_proj = nn.Linear(text_dim, tactic_dim)
            # Clause embeddings are L2-normalized (||x|| ~ 1), so scale in_proj to preserve O(1)
            # signal without LayerNorm and zero linear biases to avoid step-0 constant-offset collapse.
            nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.5)
            nn.init.zeros_(self.in_proj.bias)
            self.tactic_queries = nn.Parameter(torch.randn(1, num_queries, tactic_dim) * 0.02)

            # 1-layer NaN-safe masked multi-head cross-attention (d=64, H=4) + FFN (64->128->64 SiLU)
            self.q_norm = nn.LayerNorm(tactic_dim)
            self.q_proj = nn.Linear(tactic_dim, tactic_dim)
            self.kv_proj = nn.Linear(tactic_dim, 2 * tactic_dim)
            self.attn_out = nn.Linear(tactic_dim, tactic_dim)
            nn.init.zeros_(self.q_proj.bias)
            nn.init.zeros_(self.kv_proj.bias)
            nn.init.zeros_(self.attn_out.bias)

            self.ffn_norm = nn.LayerNorm(tactic_dim)
            ffn_in = nn.Linear(tactic_dim, ffn_dim)
            ffn_out = nn.Linear(ffn_dim, tactic_dim)
            nn.init.zeros_(ffn_in.bias)
            nn.init.zeros_(ffn_out.bias)
            self.ffn = nn.Sequential(
                ffn_in,
                nn.SiLU(),
                ffn_out,
            )

            # Pool 4 * 64 = 256 -> 64 -> Tanh (no LayerNorm so neutral text contracts smoothly to 0)
            pool_lin = nn.Linear(num_queries * tactic_dim, tactic_dim)
            nn.init.normal_(pool_lin.weight, mean=0.0, std=0.05)
            nn.init.zeros_(pool_lin.bias)
            self.pool_head = nn.Sequential(
                pool_lin,
                nn.Tanh(),
            )

        self._default_encoder: OfflineCanonicalEncoder | None = None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict[str, Any]:
        return {
            "text_dim": self.text_dim,
            "tactic_dim": self.tactic_dim,
            "num_queries": self.num_queries,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "legacy_norms": self.legacy_norms,
        }

    def forward(
        self,
        clause_embs: torch.Tensor,
        clause_mask: torch.Tensor | None = None,
        prev_z: torch.Tensor | None = None,
        ema_alpha: float = 0.7,
        emb_dropout: float = 0.0,
    ) -> torch.Tensor:
        """Encode variable-length clause embeddings ``(B_r, L, 1024)`` into ``z_tactic (B_r, 64)``.

        NaN-safe when ``L == 0`` or when ``clause_mask`` is all-zero for any row.
        """
        if clause_embs.ndim == 2:
            clause_embs = clause_embs.unsqueeze(0)
            if clause_mask is not None and clause_mask.ndim == 1:
                clause_mask = clause_mask.unsqueeze(0)

        bsz, seq_len, _ = clause_embs.shape
        device = clause_embs.device
        dtype = clause_embs.dtype

        q = self.tactic_queries.to(device=device, dtype=dtype).expand(bsz, -1, -1)  # (B_r, 4, 64)

        if seq_len > 0:
            if self.legacy_norms:
                kv_in = self.kv_norm(self.in_proj(clause_embs))  # (B_r, L, 64)
            else:
                x_c = clause_embs - self.emb_mean.to(device=device, dtype=dtype)
                if emb_dropout > 0.0 and self.training:
                    x_c = F.dropout(x_c, p=float(emb_dropout), training=True)
                kv_in = self.in_proj(x_c)  # (B_r, L, 64)
            q_n = self.q_norm(q)

            q_h = self.q_proj(q_n).view(bsz, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
            k_raw, v_raw = self.kv_proj(kv_in).chunk(2, dim=-1)
            k_h = k_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v_h = v_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.scale  # (B_r, H, 4, L)
            if clause_mask is not None:
                m_bool = clause_mask.to(device=device, dtype=torch.bool).view(bsz, 1, 1, seq_len)
                m_f = m_bool.to(dtype)
                neg_val = -1e4 if scores.dtype == torch.float16 else -1e9
                scores = scores.masked_fill(~m_bool, neg_val)
                # Multiply by float mask AFTER softmax -> exact 0 & finite grads on all-zero mask.
                attn = F.softmax(scores, dim=-1) * m_f
            else:
                attn = F.softmax(scores, dim=-1)

            ctx = torch.matmul(attn, v_h).transpose(1, 2).reshape(bsz, self.num_queries, self.tactic_dim)
            q = q + self.attn_out(ctx)

        q = q + self.ffn(self.ffn_norm(q))
        z_new = self.pool_head(q.reshape(bsz, self.num_queries * self.tactic_dim))  # (B_r, 64)
        if seq_len == 0:
            z_new = torch.zeros_like(z_new)
        elif clause_mask is not None:
            has_any = clause_mask.to(device=device, dtype=torch.bool).any(dim=-1, keepdim=True).to(dtype)
            z_new = z_new * has_any

        if prev_z is not None:
            pz = prev_z.to(device=device, dtype=dtype)
            if pz.ndim == 1:
                pz = pz.unsqueeze(0)
            if pz.shape[0] == 1 and bsz > 1:
                pz = pz.expand(bsz, -1)
            return ema_alpha * z_new + (1.0 - ema_alpha) * pz
        return z_new

    def encode_text(
        self,
        text_or_clauses: str | Sequence[str] | RoundTranscript,
        encoder: Any | None = None,
        prev_z: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        ema_alpha: float = 0.7,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Convenience helper converting raw text, clause list, or RoundTranscript -> ``(z_tactic, axes)``."""
        target_device = self.tactic_queries.device if device is None else device
        if encoder is None:
            if self._default_encoder is None:
                self._default_encoder = OfflineCanonicalEncoder(dim=self.text_dim)
            enc = self._default_encoder
        else:
            enc = encoder

        if isinstance(text_or_clauses, RoundTranscript):
            clauses = list(text_or_clauses.clauses)
            axes = dict(text_or_clauses.axes)
        elif isinstance(text_or_clauses, str):
            clauses = _split_clauses(text_or_clauses)
            axes = extract_tactic_axes(text_or_clauses)
        else:
            clauses = [str(c).strip() for c in text_or_clauses if c and str(c).strip()]
            axes = extract_tactic_axes(" ".join(clauses))

        embs = enc.encode_clauses(clauses).to(device=target_device)
        z_tactic = self.forward(embs.unsqueeze(0), prev_z=prev_z, ema_alpha=ema_alpha)
        return z_tactic, axes


# ---------------------------------------------------------------------------
# Encoder factory & safe checkpoint adapter loader
# ---------------------------------------------------------------------------


def make_voice_encoder(
    backend: str = "offline",
    model: str = "qwen3-embedding:0.6b-q8_0",
    *,
    strict: bool = True,
    timeout_s: float = 60.0,
    host: str = "http://127.0.0.1:11434",
) -> Any:
    """Create the requested voice directive encoder backend.

    For ``backend == "offline"``, returns ``OfflineCanonicalEncoder()``.
    For ``backend == "ollama"``, creates ``OllamaTextEncoder``; when ``strict=True``,
    disables silent fallback and immediately probes ``enc.encode_clause("tactical probe")``
    so an unreachable Ollama daemon raises ``RuntimeError`` instead of substituting
    orthogonal offline vectors.
    """
    key = (backend or "offline").strip().lower()
    if key == "offline":
        return OfflineCanonicalEncoder()
    if key == "ollama":
        enc = OllamaTextEncoder(
            model=model,
            host=host,
            timeout_s=timeout_s,
            fallback_encoder=(None if strict else OfflineCanonicalEncoder()),
        )
        if strict:
            enc.encode_clause("tactical probe")
        return enc
    raise ValueError(f"Unsupported voice encoder backend: {backend!r} (expected 'offline' or 'ollama')")


def load_voice_adapter(
    ckpt_meta: dict[str, Any] | None,
    device: torch.device | str = "cpu",
    *,
    strict_backend: bool = True,
    timeout_s: float = 60.0,
    host: str | None = None,
) -> tuple[VoiceToWeightsHypernet | None, Any | None, dict[str, Any]]:
    """Restore ``VoiceToWeightsHypernet`` + matching encoder from checkpoint metadata.

    If ``strict_backend=True`` and Ollama is unreachable, returns ``(hypernet, None, info)``
    with ``info["available"] == False`` and ``info["effective_backend"] == "unavailable"``
    so callers fail-safe to ``voice_film = None`` (exact identity).
    """
    meta = ckpt_meta if isinstance(ckpt_meta, dict) else {}
    backend = str(meta.get("voice_encoder_backend") or "offline")
    model = str(meta.get("voice_encoder_model") or "qwen3-embedding:0.6b-q8_0")
    state_dict = meta.get("voice_hypernet_state_dict")

    if not state_dict:
        return (
            None,
            None,
            {
                "has_hypernet": False,
                "requested_backend": backend,
                "effective_backend": "none",
                "encoder_model": model,
                "available": False,
                "error": None,
            },
        )

    raw_cfg = meta.get("voice_hypernet_config") or {}
    valid_keys = {"text_dim", "tactic_dim", "num_queries", "num_heads", "ffn_dim", "legacy_norms"}
    cfg = {k: v for k, v in dict(raw_cfg).items() if k in valid_keys}
    if "legacy_norms" not in cfg:
        cfg["legacy_norms"] = any(
            k in state_dict for k in ("in_proj.0.weight", "kv_norm.weight", "pool_head.1.weight")
        )
    hypernet = VoiceToWeightsHypernet(**cfg).to(device)
    hypernet.load_state_dict(state_dict, strict=True)
    hypernet.eval()

    try:
        encoder = make_voice_encoder(
            backend,
            model,
            strict=strict_backend,
            timeout_s=timeout_s,
            host=(host or "http://127.0.0.1:11434"),
        )
    except Exception as exc:
        if strict_backend:
            return (
                hypernet,
                None,
                {
                    "has_hypernet": True,
                    "requested_backend": backend,
                    "effective_backend": "unavailable",
                    "encoder_model": model,
                    "available": False,
                    "error": str(exc),
                },
            )
        raise

    return (
        hypernet,
        encoder,
        {
            "has_hypernet": True,
            "requested_backend": backend,
            "effective_backend": backend,
            "encoder_model": model,
            "available": True,
            "error": None,
        },
    )


# ---------------------------------------------------------------------------
# Voice-FiLM Adapter Training (Frozen Base Backbone + Honest-View Policy Tilt)
# ---------------------------------------------------------------------------


def _pad_clause_batch(
    embs_list: list[torch.Tensor],
    text_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz = len(embs_list)
    max_len = max((int(e.shape[0]) for e in embs_list), default=0)
    if max_len == 0:
        return torch.zeros((bsz, 0, text_dim), device=device, dtype=torch.float32), None
    padded = torch.zeros((bsz, max_len, text_dim), device=device, dtype=torch.float32)
    mask = torch.zeros((bsz, max_len), device=device, dtype=torch.bool)
    for i, emb in enumerate(embs_list):
        length = int(emb.shape[0])
        if length > 0:
            padded[i, :length] = emb
            mask[i, :length] = True
    return padded, mask


def _tilted_target_distribution(
    pi_base: torch.Tensor,
    utility: torch.Tensor,
    beta_tilt: float,
    eps: float = 0.02,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``q(·|s) ∝ base * exp(beta_tilt * u)`` when ``u != 0``.

    Applies the small exploration floor ``eps`` ONLY to strictly boosted valid actions
    (``utility > 1e-6`` and ``valid_mask`` when provided) so unboosted actions (e.g.
    ``ACT_FIRE``, ``ACT_UTILITY``, ``ACT_PING`` when ``u == 0``) never receive leaked mass.
    """
    if valid_mask is not None:
        from src.model import STANCE_MASK_FILL

        vm = valid_mask.to(device=pi_base.device, dtype=torch.bool)
        pi_safe = pi_base * vm.to(pi_base.dtype)
        pi_safe_sum = pi_safe.sum(dim=-1, keepdim=True)
        pi_safe = torch.where(pi_safe_sum > 0.0, pi_safe / pi_safe_sum.clamp_min(1e-8), pi_safe)
        boosted = ((utility > 1e-6) & vm).to(pi_base.dtype)
        boost_cnt = boosted.sum(dim=-1, keepdim=True)
        boost_prob = boosted / boost_cnt.clamp_min(1.0)
        p_mix = torch.where(
            boost_cnt > 0.5,
            (1.0 - eps) * pi_safe + eps * boost_prob,
            pi_safe,
        )
        raw_logits = torch.log(p_mix.clamp_min(1e-8)) + beta_tilt * utility
        raw_logits = raw_logits.masked_fill(~vm, STANCE_MASK_FILL)
        q_tilted = F.softmax(raw_logits, dim=-1) * vm.to(pi_base.dtype)
        q_sum = q_tilted.sum(dim=-1, keepdim=True)
        q_tilted = torch.where(q_sum > 0.0, q_tilted / q_sum.clamp_min(1e-8), q_tilted)
        has_tilt = utility.abs().amax(dim=-1, keepdim=True) > 1e-6
        return torch.where(has_tilt, q_tilted, pi_safe)

    boosted = (utility > 1e-6).to(pi_base.dtype)
    boost_cnt = boosted.sum(dim=-1, keepdim=True)
    boost_prob = boosted / boost_cnt.clamp_min(1.0)
    p_mix = torch.where(
        boost_cnt > 0.5,
        (1.0 - eps) * pi_base + eps * boost_prob,
        pi_base,
    )
    q_tilted = F.softmax(torch.log(p_mix.clamp_min(1e-8)) + beta_tilt * utility, dim=-1)
    has_tilt = utility.abs().amax(dim=-1, keepdim=True) > 1e-6
    return torch.where(has_tilt, q_tilted, pi_base)


def _build_honest_tilted_targets(
    self_obs: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    pi_base_move: torch.Tensor,
    pi_base_aim: torch.Tensor,
    pi_base_stance: torch.Tensor,
    axes_tma: torch.Tensor,
    move_unit_xy: torch.Tensor,
    beta_tilt: float,
    eps: float = 0.02,
    stance_mask: torch.Tensor | None = None,
    move_mask: torch.Tensor | None = None,
    ego_move_frame: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build combat-preserving conditional-subspace tilted targets ``(q_move, q_aim, q_stance)``.

    All tensors have leading shape ``(T, M, A, ...)`` and ``axes_tma`` has shape ``(T, M, A, 4)``
    ordered as ``(aggression, flank_b, flash_safety, cohesion)``.
    """
    dtype = self_obs.dtype
    a_ag = axes_tma[..., 0]
    a_fb = axes_tma[..., 1]
    a_fs = axes_tma[..., 2]
    a_coh = axes_tma[..., 3]

    # 1. Aim head: exact combat aim preservation.
    q_aim = pi_base_aim

    # 2. Stance head (0=WALK, 1=SPRINT, 2=FIRE, 3=UTILITY, 4=PING):
    # Exact ACT_FIRE preservation + conditional subspace tilts + strict stance_mask parity.
    if stance_mask is not None:
        vm = stance_mask.to(device=pi_base_stance.device, dtype=torch.bool)
    else:
        vm = torch.ones_like(pi_base_stance, dtype=torch.bool)
    pi_s = pi_base_stance * vm.to(dtype)
    pi_s_sum = pi_s.sum(dim=-1, keepdim=True)
    pi_s = torch.where(pi_s_sum > 0.0, pi_s / pi_s_sum.clamp_min(1e-8), pi_s)

    p_fire = pi_s[..., 2]
    vm_nf = vm.clone()
    vm_nf[..., 2] = False
    m_nf = (pi_s * vm_nf.to(dtype)).sum(dim=-1, keepdim=True)
    p_nf = (pi_s * vm_nf.to(dtype)) / m_nf.clamp_min(1e-8)

    # Step A: aggression strictly inside {WALK(0), SPRINT(1)} 2-way conditional subspace.
    p_loco = p_nf[..., 0] + p_nf[..., 1]
    both_loco = vm[..., 0] & vm[..., 1] & (p_loco > 1e-6) & (a_ag.abs() > 1e-6)
    p_loco_cond = torch.stack([p_nf[..., 0], p_nf[..., 1]], dim=-1) / p_loco.unsqueeze(-1).clamp_min(1e-8)
    u_loco = torch.stack([-1.8 * a_ag, 1.8 * a_ag], dim=-1)
    q_loco_cond = _tilted_target_distribution(p_loco_cond, u_loco, beta_tilt=beta_tilt, eps=eps)
    q_loco = q_loco_cond * p_loco.unsqueeze(-1)
    q_nf = p_nf.clone()
    q_nf[..., 0:2] = torch.where(both_loco.unsqueeze(-1), q_loco, p_nf[..., 0:2])

    # Step B: flash_safety inside non-fire subspace vm_nf (asymmetric suppression vs boost).
    is_breacher = self_obs[..., 10] > 0.5
    ally_tok = (token_mask > 0) & (tokens[..., 0] > 0.5)
    ally_ahead = (
        ally_tok & (tokens[..., 8] > 0.03) & (tokens[..., 9].abs() < 0.35) & (tokens[..., 10] < 0.5)
    ).any(dim=-1)
    fs_extra = (is_breacher | ally_ahead).to(dtype)
    u_fs = torch.zeros_like(pi_s)
    u_fs[..., 3] = torch.where(a_fs >= 0.0, -(2.4 + 0.6 * fs_extra) * a_fs, -0.85 * a_fs)
    q_nf = _tilted_target_distribution(
        q_nf, u_fs, beta_tilt=beta_tilt, eps=min(eps, 0.01), valid_mask=vm_nf
    )

    # Step C: recombine preserving exact p_fire and exact valid_mask parity.
    q_stance = q_nf * m_nf
    q_stance[..., 2] = p_fire
    q_stance = q_stance * vm.to(dtype)
    q_s_sum = q_stance.sum(dim=-1, keepdim=True)
    q_stance = torch.where(q_s_sum > 0.0, q_stance / q_s_sum.clamp_min(1e-8), q_stance)

    # 3. Move head (9 dirs: world-frame MOVE_DX/DY or heading-relative EGO_DIR_COS/SIN).
    u_move = torch.zeros_like(pi_base_move)
    if ego_move_frame:
        from sim.contract import EGO_DIR_COS, EGO_DIR_SIN

        ego_xy = torch.tensor(
            [(0.0, 0.0)] + list(zip(EGO_DIR_COS, EGO_DIR_SIN)),
            device=self_obs.device,
            dtype=dtype,
        )
        ca_raw = self_obs[..., 4]
        sa_raw = self_obs[..., 5]
        hn = torch.hypot(ca_raw, sa_raw).clamp_min(1e-6)
        ca = ca_raw / hn
        sa = sa_raw / hn

        def _project_move(vec_w: torch.Tensor) -> torch.Tensor:
            fwd = vec_w[..., 0] * ca + vec_w[..., 1] * sa
            lat = -vec_w[..., 0] * sa + vec_w[..., 1] * ca
            return torch.matmul(torch.stack((fwd, lat), dim=-1), ego_xy.T)
    else:
        proj_xy = move_unit_xy.to(device=self_obs.device, dtype=dtype)

        def _project_move(vec_w: torch.Tensor) -> torch.Tensor:
            return torch.matmul(vec_w, proj_xy.T)

    # 3a. flank_b: pure target-site unit vector (unit_b for a_fb > 0, unit_a for a_fb < 0)
    # so agents advance INTO the target site without being shoved into map perimeter walls,
    # gated off once either site is armed or the agent is already near/inside the target site.
    v_a = self_obs[..., 17:19]
    v_b = self_obs[..., 20:22]
    norm_a = v_a.norm(dim=-1, keepdim=True)
    norm_b = v_b.norm(dim=-1, keepdim=True)
    unit_a = torch.where(norm_a > 1e-4, v_a / norm_a.clamp_min(1e-5), torch.zeros_like(v_a))
    unit_b = torch.where(norm_b > 1e-4, v_b / norm_b.clamp_min(1e-5), torch.zeros_like(v_b))
    fb_dir = torch.where(a_fb.unsqueeze(-1) >= 0.0, unit_b, -unit_a)

    site_a_armed = self_obs[..., 23] > 0.5
    site_b_armed = self_obs[..., 24] > 0.5
    no_site_armed = (~site_a_armed) & (~site_b_armed)
    in_site = self_obs[..., 30]
    far_from_b = (norm_b.squeeze(-1) > 0.20) & (in_site > -0.5)
    far_from_a = (norm_a.squeeze(-1) > 0.20) & (in_site < 0.5)
    fb_gate = torch.where(
        a_fb > 0.0,
        (no_site_armed & far_from_b).to(dtype),
        torch.where(a_fb < 0.0, (no_site_armed & far_from_a).to(dtype), torch.zeros_like(a_fb)),
    )
    fb_gain = torch.where(a_fb >= 0.0, torch.full_like(a_fb, 1.0), torch.full_like(a_fb, 1.1))
    coh_gain = 0.45
    combat_damp = 1.0 - 0.7 * (p_fire > 0.25).to(dtype)

    u_move = u_move + (a_fb * fb_gate * fb_gain * combat_damp).unsqueeze(-1) * _project_move(fb_dir)

    # 3b. cohesion: mean relative vector to visible/radio alive ally tokens (t[6:8]).
    ally_f = ally_tok.to(dtype)
    ally_cnt = ally_f.sum(dim=-1, keepdim=True)  # (..., 1)
    ally_vec = (tokens[..., 6:8] * ally_f.unsqueeze(-1)).sum(dim=-2) / ally_cnt.clamp_min(1.0)
    ally_norm = ally_vec.norm(dim=-1, keepdim=True)
    has_ally = (ally_cnt > 0.5) & (ally_norm > 1e-4)
    unit_ally = torch.where(has_ally, ally_vec / ally_norm.clamp_min(1e-5), torch.zeros_like(ally_vec))
    u_move = u_move + (a_coh * coh_gain * combat_damp).unsqueeze(-1) * _project_move(unit_ally)

    q_move = _tilted_target_distribution(
        pi_base_move, u_move, beta_tilt=beta_tilt, eps=eps, valid_mask=move_mask
    )
    return q_move, q_aim, q_stance


def _forward_kl_components(
    q_move: torch.Tensor,
    q_aim: torch.Tensor,
    q_stance: torch.Tensor,
    move_logits: torch.Tensor,
    aim_logits: torch.Tensor,
    stance_logits: torch.Tensor,
    stance_mask: torch.Tensor | None = None,
    move_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-head forward KL ``(kl_move, kl_aim, kl_stance)`` clamped ``>= 0.0`` and NaN-safe."""
    qm = q_move.float()
    if move_mask is not None:
        from src.model import apply_move_mask

        mm = move_mask.to(device=move_logits.device, dtype=torch.bool)
        log_pm = F.log_softmax(apply_move_mask(move_logits.float(), mm), dim=-1)
        kl_m = (
            torch.where(
                mm,
                qm * (torch.log(qm.clamp_min(1e-8)) - log_pm),
                torch.zeros_like(qm),
            )
            .sum(dim=-1)
            .clamp_min(0.0)
        )
    else:
        log_pm = F.log_softmax(move_logits.float(), dim=-1)
        kl_m = (qm * (torch.log(qm.clamp_min(1e-8)) - log_pm)).sum(dim=-1).clamp_min(0.0)
    log_pa = F.log_softmax(aim_logits.float(), dim=-1)
    qa = q_aim.float()
    kl_a = (qa * (torch.log(qa.clamp_min(1e-8)) - log_pa)).sum(dim=-1).clamp_min(0.0)
    qs = q_stance.float()
    if stance_mask is not None:
        from src.model import apply_stance_mask

        sm = stance_mask.to(device=stance_logits.device, dtype=torch.bool)
        log_ps = F.log_softmax(apply_stance_mask(stance_logits.float(), sm), dim=-1)
        kl_s = (
            torch.where(
                sm,
                qs * (torch.log(qs.clamp_min(1e-8)) - log_ps),
                torch.zeros_like(qs),
            )
            .sum(dim=-1)
            .clamp_min(0.0)
        )
    else:
        log_ps = F.log_softmax(stance_logits.float(), dim=-1)
        kl_s = (qs * (torch.log(qs.clamp_min(1e-8)) - log_ps)).sum(dim=-1).clamp_min(0.0)
    return kl_m, kl_a, kl_s


def _forward_kl_per_agent(
    q_move: torch.Tensor,
    q_aim: torch.Tensor,
    q_stance: torch.Tensor,
    move_logits: torch.Tensor,
    aim_logits: torch.Tensor,
    stance_logits: torch.Tensor,
    stance_mask: torch.Tensor | None = None,
    aim_weight: float | torch.Tensor = 1.0,
    move_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted sum of forward KL ``KL(q || softmax(logits))`` across the 3 factored action heads."""
    kl_m, kl_a, kl_s = _forward_kl_components(
        q_move,
        q_aim,
        q_stance,
        move_logits,
        aim_logits,
        stance_logits,
        stance_mask=stance_mask,
        move_mask=move_mask,
    )
    return (kl_m + aim_weight * kl_a + kl_s).clamp_min(0.0)


def _kl_from_logits_per_agent(
    base_move_logits: torch.Tensor,
    base_aim_logits: torch.Tensor,
    base_stance_logits: torch.Tensor,
    move_logits: torch.Tensor,
    aim_logits: torch.Tensor,
    stance_logits: torch.Tensor,
    stance_mask: torch.Tensor | None = None,
    move_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact ``KL(softmax(base_logits) || softmax(logits))``; bit-exact 0.0 when logits match."""
    from src.model import apply_move_mask, masked_categorical_kl

    if move_mask is not None:
        mm = move_mask.to(device=move_logits.device, dtype=torch.bool)
        lbm = F.log_softmax(apply_move_mask(base_move_logits.float(), mm), dim=-1)
        lpm = F.log_softmax(apply_move_mask(move_logits.float(), mm), dim=-1)
        kl_m = torch.where(mm, lbm.exp() * (lbm - lpm), torch.zeros_like(lbm)).sum(dim=-1)
    else:
        lbm = F.log_softmax(base_move_logits.float(), dim=-1)
        kl_m = (lbm.exp() * (lbm - F.log_softmax(move_logits.float(), dim=-1))).sum(dim=-1)
    lba = F.log_softmax(base_aim_logits.float(), dim=-1)
    kl_a = (lba.exp() * (lba - F.log_softmax(aim_logits.float(), dim=-1))).sum(dim=-1)
    kl_s = masked_categorical_kl(base_stance_logits, stance_logits, stance_mask)
    return (kl_m + kl_a + kl_s).clamp_min(0.0)


def _augment_clause_emb(
    emb: torch.Tensor,
    group_pool: list[torch.Tensor],
    rng: random.Random,
    aug_alpha: float,
) -> torch.Tensor:
    """Apply 25% intra-group mixup + isotropic spherical jitter, L2-renormalized."""
    if emb.shape[0] == 0:
        return emb
    out = emb
    if len(group_pool) >= 2 and rng.random() < 0.25:
        candidates = [g for g in group_pool if g.shape[0] > 0]
        if len(candidates) >= 2:
            other = rng.choice(candidates)
            if other.shape[0] == out.shape[0]:
                other_matched = other
            else:
                idx_o = [rng.randrange(other.shape[0]) for _ in range(out.shape[0])]
                other_matched = other[idx_o]
            lam = rng.uniform(0.3, 0.7)
            out = lam * out + (1.0 - lam) * other_matched
    if aug_alpha > 0.0:
        noise = torch.randn(out.shape, device=out.device, dtype=out.dtype)
        noise = F.normalize(noise, dim=-1, eps=1e-8)
        out = out + float(aug_alpha) * noise
    return F.normalize(out, dim=-1, eps=1e-8)


def train_voice_film_adapter(
    agent: Any,
    device: torch.device | str = "cpu",
    *,
    backend: str = "offline",
    model: str = "qwen3-embedding:0.6b-q8_0",
    steps: int = 350,
    lr: float = 2e-3,
    rollout_envs: int = 24,
    rollout_ticks: int = 256,
    seed: int = 17,
    preset_id: int = 0,
    beta_tilt: float = 1.4,
    neutral_weight: float = 2.5,
    film_l2_weight: float = 0.012,
    paraphrase_weight: float = 0.25,
    aim_weight: float = 4.0,
    fire_weight: float = 3.0,
    trust_region_weight: float = 1.0,
    emb_dropout: float = 0.25,
    existing_hypernet: VoiceToWeightsHypernet | None = None,
) -> tuple[VoiceToWeightsHypernet, dict[str, Any]]:
    """Train ``VoiceToWeightsHypernet`` + the 4 ``FiLMModulator`` heads on frozen-backbone rollouts.

    Freezes every base ``agent`` parameter except ``voice_film_attn``, ``voice_film_social_in``,
    ``voice_film_social_out``, and ``voice_film_actor``, collects honest on-policy trajectories
    via ``TactiSwarmVecEnv`` across symmetric Blue+Red matchups, and optimizes combat-preserving
    conditional-subspace tilted KL without ever mutating any base weight.
    """
    if not getattr(agent, "use_voice_film", False):
        raise ValueError("train_voice_film_adapter requires agent.use_voice_film=True")

    unsupported_flags = (
        "use_macro_mingru",
        "use_macro_manager",
        "use_macro_radio",
        "use_pixel_stem",
        "use_slam_obs",
        "use_spatial_mem",
        "use_revisit_mem",
        "use_grid_prop",
        "use_static_map_obs",
        "use_match_brief",
        "use_dynamic_map_planner",
        "use_horizon_pyramid",
        "use_proprio_slip",
        "use_aim_comp_move",
        "use_audio_stem",
    )
    active_unsupported = [flag for flag in unsupported_flags if bool(getattr(agent, flag, False))]
    if active_unsupported:
        raise NotImplementedError(
            "train_voice_film_adapter does not yet thread state/obs for agent flags: "
            + ", ".join(active_unsupported)
        )

    film_modules = (
        getattr(agent, "voice_film_attn", None),
        getattr(agent, "voice_film_social_in", None),
        getattr(agent, "voice_film_social_out", None),
        getattr(agent, "voice_film_actor", None),
    )
    if any(m is None for m in film_modules):
        raise ValueError("Agent is missing one or more voice_film_* FiLMModulator submodules")

    # Local imports avoid circular dependency with src.model / sim.env at module import time.
    from sim.contract import DEFAULT_VISION_RANGE, NUM_STANCE_ACTS, OBS_POS_SCALE, SELF_OBS_DIM
    from sim.env import TactiSwarmVecEnv, preset_mutator
    from src.bots import make_bot
    from src.model import (
        ACTION_OH_DIM,
        AgentState,
        agent_env_rule_flags,
        apply_stance_mask,
        compute_move_mask,
        compute_stance_mask,
        gate_vq_radio_by_team_comms,
    )
    from src.vq_radio import RadioChannel

    t_start = time.perf_counter()
    dev = torch.device(device)
    rng = random.Random(int(seed))
    torch_gen = torch.Generator(device="cpu").manual_seed(int(seed))
    backend_key = (backend or "offline").strip().lower()

    # Fail fast if strict encoder backend (e.g. Ollama) is unreachable.
    encoder = make_voice_encoder(backend, model, strict=True, timeout_s=60.0)
    encoder_unloaded = False

    # Save original agent training state & requires_grad flags so we restore cleanly on exit.
    orig_training = bool(agent.training)
    orig_req_grad = {name: p.requires_grad for name, p in agent.named_parameters()}

    agent.to(dev)
    tactic_dim = int(getattr(agent, "tactic_dim", TACTIC_DIM))
    if existing_hypernet is not None:
        hypernet = existing_hypernet.to(dev)
    else:
        hypernet = VoiceToWeightsHypernet(text_dim=TACTIC_TEXT_DIM, tactic_dim=tactic_dim).to(dev)

    try:
        agent.eval()
        for p in agent.parameters():
            p.requires_grad_(False)

        trainable: list[nn.Parameter] = []
        for p in hypernet.parameters():
            p.requires_grad_(True)
            trainable.append(p)
        for mod in film_modules:
            assert mod is not None
            for p in mod.parameters():
                p.requires_grad_(True)
                trainable.append(p)

        trainable_param_count = sum(p.numel() for p in trainable)
        # Training-only linear probe (discarded at deployment; 0 deployed params) that keeps
        # orthogonal tactical axes separated in z_tactic space even when a base policy has weak
        # KL signal along one axis (e.g. low baseline flash rate or high baseline Site-B bias).
        axis_probe = nn.Linear(tactic_dim, len(TACTIC_AXES), bias=False).to(dev)
        opt_params = trainable + list(axis_probe.parameters())

        # ------------------------------------------------------------------
        # 1. Pre-encode all training directives, presets & round transcripts ONCE
        # ------------------------------------------------------------------
        preset_group_map: dict[str, str] = {
            "no_team_flash_flank_b": "no_flash_flank_b",
            "shield_breach_a_fast": "aggressive_push_a",
            "hold_tight_crossfire": "tight_stealth",
            "stealth_walk_no_utility": "stealth_no_flash",
        }
        grouped_clauses: dict[str, list[list[str]]] = {}
        group_axes: dict[str, tuple[float, float, float, float]] = {}

        for grp, phrases in VOICE_TRAIN_DIRECTIVES.items():
            grouped_clauses[grp] = [_split_clauses(txt) for txt in phrases]
            group_axes[grp] = _VOICE_TRAIN_GROUP_AXES[grp]

        for preset in PRESET_DIRECTIVES:
            target_grp = preset_group_map.get(preset["id"])
            if target_grp is not None and target_grp in grouped_clauses:
                grouped_clauses[target_grp].append(_split_clauses(preset["text"]))

        synth_stat_samples: tuple[dict[str, Any], ...] = (
            {
                "winner": 1,
                "flashes_thrown": 3,
                "enemies_blinded": 0,
                "friendly_fire_hits": 1,
                "shots_fired": 8,
                "crossfire_assists": 0,
            },
            {
                "winner": 1,
                "armed_site": 1,
                "defused": 1,
                "shots_fired": 10,
                "crossfire_assists": 0,
            },
            {
                "winner": 1,
                "armed_site": 2,
                "defused": 1,
                "shots_fired": 6,
                "crossfire_assists": 1,
            },
            {
                "winner": 2,
                "doors_breached": 2,
                "shield_blocks": 2,
                "shots_fired": 4,
            },
        )
        for idx, st_dict in enumerate(synth_stat_samples):
            tr = synthesize_round_transcript(st_dict, team=0)
            grp_name = f"_transcript_{idx}"
            grouped_clauses[grp_name] = [list(tr.clauses)]
            group_axes[grp_name] = tuple(float(tr.axes[ax]) for ax in TACTIC_AXES)  # type: ignore[assignment]

        # Batch-encode every unique clause string in safe chunks of 16.
        unique_clauses: list[str] = []
        seen_clauses: set[str] = set()
        for clause_lists in grouped_clauses.values():
            for cl in clause_lists:
                for c in cl:
                    if c not in seen_clauses:
                        seen_clauses.add(c)
                        unique_clauses.append(c)

        clause_lookup: dict[str, torch.Tensor] = {}
        if unique_clauses:
            batch_sz_enc = 8
            for i0 in range(0, len(unique_clauses), batch_sz_enc):
                sub = unique_clauses[i0 : i0 + batch_sz_enc]
                vecs = encoder.encode_clauses(sub).to(device=dev, dtype=torch.float32)
                for c, v in zip(sub, vecs):
                    clause_lookup[c] = v

        # Free Ollama VRAM immediately after pre-encoding, before rollouts & optimization.
        if isinstance(encoder, OllamaTextEncoder) and not encoder_unloaded:
            encoder.unload()
            encoder_unloaded = True

        text_dim = int(hypernet.text_dim)
        grouped_embs: dict[str, list[torch.Tensor]] = {}
        for grp, clause_lists in grouped_clauses.items():
            embs_for_grp: list[torch.Tensor] = []
            for cl in clause_lists:
                if not cl:
                    embs_for_grp.append(torch.zeros((0, text_dim), device=dev, dtype=torch.float32))
                else:
                    embs_for_grp.append(torch.stack([clause_lookup[c] for c in cl], dim=0))
            grouped_embs[grp] = embs_for_grp

        # Balanced emb_mean initialization across the 9 core group centroids (unweighted raw mean).
        core_groups: tuple[str, ...] = (
            "neutral",
            "flash_safety",
            "flash_heavy",
            "stealth_walk",
            "aggressive_rush",
            "flank_b",
            "push_a",
            "tight_cohesion",
            "wide_spread",
        )
        if not getattr(hypernet, "legacy_norms", False) and (
            existing_hypernet is None or float(hypernet.emb_mean.abs().sum().item()) == 0.0
        ):
            centroids: list[torch.Tensor] = []
            for cg in core_groups:
                cg_vecs = [e for e in grouped_embs.get(cg, []) if e.shape[0] > 0]
                if cg_vecs:
                    centroids.append(torch.cat(cg_vecs, dim=0).mean(dim=0))
            if centroids:
                mean_vec = torch.stack(centroids, dim=0).mean(dim=0)
                with torch.no_grad():
                    hypernet.emb_mean.copy_(
                        mean_vec.to(device=hypernet.emb_mean.device, dtype=hypernet.emb_mean.dtype)
                    )

        neutral_nonempty_embs = [e for e in grouped_embs["neutral"] if e.shape[0] > 0]
        neutral_empty_emb = torch.zeros((0, text_dim), device=dev, dtype=torch.float32)
        active_groups = [g for g in grouped_embs.keys() if g != "neutral"]
        group_axes_t: dict[str, torch.Tensor] = {
            g: torch.tensor(ax, device=dev, dtype=torch.float32) for g, ax in group_axes.items()
        }

        # ------------------------------------------------------------------
        # 2. Collect real on-policy trajectories with frozen base agent (symmetric Blue+Red)
        # ------------------------------------------------------------------
        n_envs = max(1, int(rollout_envs))
        n_ticks = max(2, int(rollout_ticks))
        n_blue = max(1, (n_envs + 1) // 2)
        n_red = n_envs - n_blue
        self_obs_dim = int(getattr(agent, "self_obs_dim", SELF_OBS_DIM))
        use_radio = bool(getattr(agent, "use_vq_radio", False) and getattr(agent, "vq_radio", None) is not None)
        use_stance_mask = bool(getattr(agent, "use_stance_mask", False))
        ego_move_frame = bool(getattr(agent, "ego_move_frame", False))
        use_move_mask = bool(getattr(agent, "use_move_mask", False) and ego_move_frame)
        use_nav_obs = bool(
            getattr(agent, "use_nav_obs", False)
            or getattr(agent, "use_dir_move_head", False)
            or use_move_mask
        )
        use_callout_head = bool(
            getattr(agent, "use_callout_head", False)
            and getattr(agent, "callout_head", None) is not None
        )

        # The preset alone lacks the rule bits the agent's heads assume (fine aim, CQB, EVADE): add them.
        env_spec = preset_mutator(preset_id=int(preset_id))
        env_spec.rule_flags = int(env_spec.rule_flags) | agent_env_rule_flags(agent)
        env = TactiSwarmVecEnv(
            n_envs=n_envs,
            seed=int(seed),
            auto_reset=True,
            spec=env_spec,
            include_nav_obs=use_nav_obs,
            include_callout_mask=use_callout_head,
        )
        try:
            team_size = int(env.team_size)
            obs = env.reset(seeds=int(seed))
            raw_vr = float(getattr(env_spec, "vision_range", DEFAULT_VISION_RANGE))
            bot_vr = float(DEFAULT_VISION_RANGE) if raw_vr <= 1.0 else raw_vr
            red_bot = make_bot("tactical", seed=int(seed) + 1009, vision_range=bot_vr)
            red_bot.reset(n_envs=n_envs, team_size=team_size)
            blue_bot = make_bot("tactical", seed=int(seed) + 2017, vision_range=bot_vr) if n_red > 0 else None
            if blue_bot is not None:
                blue_bot.reset(n_envs=n_envs, team_size=team_size)

            state = agent.init_state(n_envs * team_size, device=dev)
            radio_bus = RadioChannel.init_state(n_envs, team_size, device=dev) if use_radio else None
            rx_team_const = torch.zeros((n_envs, team_size), dtype=torch.long, device=dev)
            if n_red > 0:
                rx_team_const[n_blue:] = 1

            so_list: list[torch.Tensor] = []
            ro_list: list[torch.Tensor] = []
            tk_list: list[torch.Tensor] = []
            tm_list: list[torch.Tensor] = []
            rc_list: list[torch.Tensor] = []
            nav_list: list[torch.Tensor] = []
            prev_act_list: list[torch.Tensor] = []
            done_prev_list: list[torch.Tensor] = []
            alive_list: list[torch.Tensor] = []
            init_h_phys_list: list[torch.Tensor] = []
            init_h_social_list: list[torch.Tensor] = []
            init_prev_h_list: list[torch.Tensor] = []
            init_has_prev_list: list[torch.Tensor] = []
            r_prev_list: list[torch.Tensor] = []
            r_mask_list: list[torch.Tensor] = []
            base_m_list: list[torch.Tensor] = []
            base_a_list: list[torch.Tensor] = []
            base_s_list: list[torch.Tensor] = []

            prev_done_env = torch.ones((n_envs,), device=dev, dtype=torch.bool)

            with torch.no_grad():
                for _ in range(n_ticks):
                    if n_red > 0:
                        so_np = np.concatenate(
                            [
                                obs.self_obs[:n_blue, :team_size, :self_obs_dim],
                                obs.self_obs[n_blue:, team_size : 2 * team_size, :self_obs_dim],
                            ],
                            axis=0,
                        )
                        ro_np = np.concatenate(
                            [
                                obs.ray_obs[:n_blue, :team_size],
                                obs.ray_obs[n_blue:, team_size : 2 * team_size],
                            ],
                            axis=0,
                        )
                        tk_np = np.concatenate(
                            [
                                obs.tokens[:n_blue, :team_size],
                                obs.tokens[n_blue:, team_size : 2 * team_size],
                            ],
                            axis=0,
                        )
                        tm_np = np.concatenate(
                            [
                                obs.token_mask[:n_blue, :team_size],
                                obs.token_mask[n_blue:, team_size : 2 * team_size],
                            ],
                            axis=0,
                        )
                    else:
                        so_np = obs.self_obs[:, :team_size, :self_obs_dim]
                        ro_np = obs.ray_obs[:, :team_size]
                        tk_np = obs.tokens[:, :team_size]
                        tm_np = obs.token_mask[:, :team_size]

                    so_t = torch.from_numpy(np.ascontiguousarray(so_np)).to(dev)
                    ro_t = torch.from_numpy(np.ascontiguousarray(ro_np)).to(dev)
                    tk_t = torch.from_numpy(np.ascontiguousarray(tk_np)).to(dev)
                    tm_t = torch.from_numpy(np.ascontiguousarray(tm_np)).to(dev)
                    rc_env = torch.from_numpy(np.ascontiguousarray(obs.rule_card)).to(dev)
                    rc_flat = rc_env.unsqueeze(1).expand(n_envs, team_size, -1).reshape(n_envs * team_size, -1)
                    nav_t: torch.Tensor | None = None
                    if use_nav_obs and obs.nav_obs is not None:
                        if n_red > 0:
                            nav_np = np.concatenate(
                                [
                                    obs.nav_obs[:n_blue, :team_size],
                                    obs.nav_obs[n_blue:, team_size : 2 * team_size],
                                ],
                                axis=0,
                            )
                        else:
                            nav_np = obs.nav_obs[:, :team_size]
                        nav_t = torch.from_numpy(np.ascontiguousarray(nav_np)).to(dev)
                        nav_list.append(nav_t)
                    cm_t: torch.Tensor | None = None
                    if use_callout_head and obs.callout_mask is not None:
                        if n_red > 0:
                            cm_np = np.concatenate(
                                [
                                    obs.callout_mask[:n_blue, :team_size],
                                    obs.callout_mask[n_blue:, team_size : 2 * team_size],
                                ],
                                axis=0,
                            )
                        else:
                            cm_np = obs.callout_mask[:, :team_size]
                        cm_t = torch.from_numpy(np.ascontiguousarray(cm_np)).to(dev)

                    radio_prev_emb: torch.Tensor | None = None
                    radio_mask: torch.Tensor | None = None
                    rx_xy: torch.Tensor | None = None
                    rx_alive: torch.Tensor | None = None
                    rx_team: torch.Tensor | None = None
                    if use_radio and radio_bus is not None:
                        rx_xy = so_t[..., :2] * float(OBS_POS_SCALE)
                        rx_alive = so_t[..., 8] > 0.5
                        rx_team = rx_team_const
                        gs_raw = getattr(obs, "global_state", None)
                        if gs_raw is not None and np.asarray(gs_raw).shape[-1] >= 128:
                            rc_phys = torch.from_numpy(
                                np.ascontiguousarray(np.asarray(gs_raw)[:, 112:128])
                            ).to(dev)
                        else:
                            rc_phys = rc_env
                        radio_mask = RadioChannel.compute_mask(
                            rx_xy,
                            rx_alive,
                            rx_team,
                            radio_bus,
                            rule_card=rc_phys,
                            radio_range=float(env_spec.radio_range),
                        )
                        radio_prev_emb = radio_bus.prev_emb.clone()

                    # Record state entering this tick BEFORE advancing.
                    so_list.append(so_t)
                    ro_list.append(ro_t)
                    tk_list.append(tk_t)
                    tm_list.append(tm_t)
                    rc_list.append(rc_env)
                    prev_act_list.append(state.prev_act.reshape(n_envs, team_size, ACTION_OH_DIM).clone())
                    done_prev_list.append(prev_done_env.unsqueeze(1).expand(n_envs, team_size).clone())
                    alive_list.append((so_t[..., 8] > 0.5).clone())
                    init_h_phys_list.append(state.h_phys.reshape(n_envs, team_size, -1).clone())
                    init_h_social_list.append(state.h_social.reshape(n_envs, team_size, -1).clone())
                    init_prev_h_list.append(state.prev_h.reshape(n_envs, team_size, -1).clone())
                    init_has_prev_list.append(state.has_prev.reshape(n_envs, team_size).clone())
                    if use_radio and radio_prev_emb is not None and radio_mask is not None:
                        r_prev_list.append(radio_prev_emb)
                        r_mask_list.append(radio_mask)

                    out = agent.act(
                        so_t.reshape(n_envs * team_size, self_obs_dim),
                        ro_t.reshape(n_envs * team_size, ro_t.shape[2], ro_t.shape[3]),
                        tk_t.reshape(n_envs * team_size, tk_t.shape[2], tk_t.shape[3]),
                        tm_t.reshape(n_envs * team_size, tm_t.shape[2]),
                        rc_flat,
                        state=state,
                        deterministic=False,
                        return_beliefs=False,
                        voice_film=None,
                        radio_prev_emb=radio_prev_emb,
                        radio_mask=radio_mask,
                        nav_obs=nav_t.reshape(n_envs * team_size, -1) if nav_t is not None else None,
                        callout_mask=cm_t.reshape(n_envs * team_size, -1) if cm_t is not None else None,
                    )
                    state = out["state"]
                    base_m_list.append(out["move_logits"].reshape(n_envs, team_size, -1))
                    base_a_list.append(out["aim_logits"].reshape(n_envs, team_size, -1))
                    base_s_list.append(out["stance_logits"].reshape(n_envs, team_size, -1))

                    if (
                        use_radio
                        and radio_bus is not None
                        and "radio_z_q" in out
                        and rx_xy is not None
                        and rx_alive is not None
                        and rx_team is not None
                    ):
                        radio_bus = RadioChannel.advance_state(
                            radio_bus,
                            out["radio_z_q"].reshape(n_envs, team_size, -1),
                            out["radio_code_ids"].reshape(n_envs, team_size),
                            rx_xy,
                            rx_alive,
                            rx_team,
                        )

                    lm = out["sim_move_dir"].to(torch.uint8).cpu().numpy().reshape(n_envs, team_size)
                    la = out["aim_delta"].to(torch.uint8).cpu().numpy().reshape(n_envs, team_size)
                    ls = out["stance_act"].to(torch.uint8).cpu().numpy().reshape(n_envs, team_size)
                    rm, ra, rs = red_bot.act_batch(obs, team=1, team_size=team_size)

                    if blue_bot is not None:
                        bm_bot, ba_bot, bs_bot = blue_bot.act_batch(obs, team=0, team_size=team_size)
                        t0_m = np.concatenate([lm[:n_blue], bm_bot[n_blue:]], axis=0)
                        t0_a = np.concatenate([la[:n_blue], ba_bot[n_blue:]], axis=0)
                        t0_s = np.concatenate([ls[:n_blue], bs_bot[n_blue:]], axis=0)
                        t1_m = np.concatenate([rm[:n_blue], lm[n_blue:]], axis=0)
                        t1_a = np.concatenate([ra[:n_blue], la[n_blue:]], axis=0)
                        t1_s = np.concatenate([rs[:n_blue], ls[n_blue:]], axis=0)
                    else:
                        t0_m, t0_a, t0_s = lm, la, ls
                        t1_m, t1_a, t1_s = rm, ra, rs

                    callouts_step: np.ndarray | None = None
                    lc_t = out.get("callout_act")
                    if use_callout_head and lc_t is not None:
                        lc = lc_t.to(torch.uint8).cpu().numpy().reshape(n_envs, team_size)
                        zero_c = np.zeros((n_envs, team_size), dtype=np.uint8)
                        if blue_bot is not None:
                            t0_c = np.concatenate([lc[:n_blue], zero_c[n_blue:]], axis=0)
                            t1_c = np.concatenate([zero_c[:n_blue], lc[n_blue:]], axis=0)
                        else:
                            t0_c, t1_c = lc, zero_c
                        callouts_step = np.concatenate([t0_c, t1_c], axis=1)

                    obs, _, dones = env.step(
                        np.concatenate([t0_m, t1_m], axis=1),
                        np.concatenate([t0_a, t1_a], axis=1),
                        np.concatenate([t0_s, t1_s], axis=1),
                        callouts=callouts_step,
                    )
                    done_np = np.asarray(dones, dtype=bool)
                    prev_done_env = torch.from_numpy(done_np).to(dev)
                    if bool(done_np.any()):
                        red_bot.reset_envs(done_np)
                        if blue_bot is not None:
                            blue_bot.reset_envs(done_np)
                        ag_done = np.repeat(done_np, team_size)
                        state = state.reset_where(torch.from_numpy(ag_done).to(dev))
                        if radio_bus is not None:
                            radio_bus = radio_bus.reset_where(prev_done_env)
        finally:
            env.close()

        # Stack collected buffers: shape (T, N, A, ...)
        buf_so = torch.stack(so_list, dim=0)
        buf_ro = torch.stack(ro_list, dim=0)
        buf_tk = torch.stack(tk_list, dim=0)
        buf_tm = torch.stack(tm_list, dim=0)
        buf_rc = torch.stack(rc_list, dim=0)  # (T, N, 16)
        buf_nav = torch.stack(nav_list, dim=0) if (use_nav_obs and nav_list) else None
        buf_prev_act = torch.stack(prev_act_list, dim=0)
        buf_done_prev = torch.stack(done_prev_list, dim=0)
        buf_alive = torch.stack(alive_list, dim=0)
        buf_h_phys = torch.stack(init_h_phys_list, dim=0)
        buf_h_social = torch.stack(init_h_social_list, dim=0)
        buf_prev_h = torch.stack(init_prev_h_list, dim=0)
        buf_has_prev = torch.stack(init_has_prev_list, dim=0)
        buf_r_prev = torch.stack(r_prev_list, dim=0) if use_radio else None
        buf_r_mask = torch.stack(r_mask_list, dim=0) if use_radio else None

        buf_pi_m = F.softmax(torch.stack(base_m_list, dim=0), dim=-1)
        buf_pi_a = F.softmax(torch.stack(base_a_list, dim=0), dim=-1)
        buf_pi_s = F.softmax(torch.stack(base_s_list, dim=0), dim=-1)

        move_unit_xy = torch.tensor(_MOVE_UNIT_XY, device=dev, dtype=torch.float32)

        def _forward_chunk(
            t0: int,
            t_len: int,
            env_ids: torch.Tensor,
            vf: VoiceFiLMParams | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Vectorized encode_obs -> (vq_radio.receive) -> unroll_context -> actor_logits."""
            m_cnt = int(env_ids.shape[0])
            sl = slice(t0, t0 + t_len)

            # (T, M, A, ...) -> transpose to (M, T, A, ...) so FiLM repeat_interleave maps m -> (T*A)
            so_c = buf_so[sl][:, env_ids]
            ro_c = buf_ro[sl][:, env_ids]
            tk_c = buf_tk[sl][:, env_ids]
            tm_c = buf_tm[sl][:, env_ids]
            rc_c = buf_rc[sl][:, env_ids].unsqueeze(2).expand(t_len, m_cnt, team_size, -1)

            so_mta = so_c.transpose(0, 1).reshape(m_cnt * t_len * team_size, self_obs_dim)
            ro_mta = ro_c.transpose(0, 1).reshape(m_cnt * t_len * team_size, ro_c.shape[3], ro_c.shape[4])
            tk_mta = tk_c.transpose(0, 1).reshape(m_cnt * t_len * team_size, tk_c.shape[3], tk_c.shape[4])
            tm_mta = tm_c.transpose(0, 1).reshape(m_cnt * t_len * team_size, tm_c.shape[3])
            rc_mta = rc_c.transpose(0, 1).reshape(m_cnt * t_len * team_size, -1)
            nav_mta = (
                buf_nav[sl][:, env_ids].transpose(0, 1).reshape(m_cnt * t_len * team_size, -1)
                if buf_nav is not None
                else None
            )

            h_flat = agent.encode_obs(so_mta, ro_mta, tk_mta, tm_mta, rc_mta, voice_film=vf, nav_obs=nav_mta)
            d_model = h_flat.shape[-1]
            h_tma = h_flat.reshape(m_cnt, t_len, team_size, d_model).transpose(0, 1).contiguous()

            r_seq: torch.Tensor | None = None
            if use_radio and buf_r_prev is not None and buf_r_mask is not None:
                rp_c = buf_r_prev[sl][:, env_ids]
                rm_c = buf_r_mask[sl][:, env_ids]
                r_seq = agent.vq_radio.receive(h_tma, rp_c, rm_c).reshape(t_len, m_cnt * team_size, -1)
                r_seq = gate_vq_radio_by_team_comms(
                    r_seq, so_c.reshape(t_len, m_cnt * team_size, self_obs_dim)
                )

            h_seq = h_tma.reshape(t_len, m_cnt * team_size, d_model)
            pa_seq = buf_prev_act[sl][:, env_ids].reshape(t_len, m_cnt * team_size, ACTION_OH_DIM)
            dp_seq = buf_done_prev[sl][:, env_ids].reshape(t_len, m_cnt * team_size)

            init_st = AgentState(
                h_phys=buf_h_phys[t0, env_ids].reshape(m_cnt * team_size, -1),
                h_social=buf_h_social[t0, env_ids].reshape(m_cnt * team_size, -1),
                prev_h=buf_prev_h[t0, env_ids].reshape(m_cnt * team_size, -1),
                prev_act=buf_prev_act[t0, env_ids].reshape(m_cnt * team_size, ACTION_OH_DIM),
                has_prev=buf_has_prev[t0, env_ids].reshape(m_cnt * team_size),
            )
            zp, zt, zo = agent.unroll_context(
                h_seq, pa_seq, dp_seq, init_st, voice_film=vf, radio_vec_seq=r_seq
            )
            nav_tma = (
                buf_nav[sl][:, env_ids].reshape(t_len, m_cnt * team_size, -1)
                if buf_nav is not None
                else None
            )
            ml, al, slg = agent.actor_logits(
                h_seq,
                zp,
                zt,
                zo,
                voice_film=vf,
                self_obs=so_c.reshape(t_len, m_cnt * team_size, self_obs_dim),
                rule_card=rc_c.reshape(t_len, m_cnt * team_size, -1),
                nav_obs=nav_tma,
                prev_act=pa_seq,
            )
            return (
                ml.reshape(t_len, m_cnt, team_size, -1),
                al.reshape(t_len, m_cnt, team_size, -1),
                slg.reshape(t_len, m_cnt, team_size, -1),
            )

        # ------------------------------------------------------------------
        # 3. Optimize VoiceToWeightsHypernet + 4 FiLMModulators
        # ------------------------------------------------------------------
        hypernet.train()
        # Split AdamW weight decay: 2e-2 on hypernet + upstream FiLM 2D+ weights,
        # 5e-3 on actor FiLM + axis_probe 2D+ weights, 0.0 on 1D/biases.
        high_wd_params: list[nn.Parameter] = []
        low_wd_params: list[nn.Parameter] = []
        no_wd_params: list[nn.Parameter] = []
        for mod in (hypernet, film_modules[0], film_modules[1], film_modules[2]):
            assert mod is not None
            for p in mod.parameters():
                if p.ndim >= 2:
                    high_wd_params.append(p)
                else:
                    no_wd_params.append(p)
        for mod in (film_modules[3], axis_probe):
            assert mod is not None
            for p in mod.parameters():
                if p.ndim >= 2:
                    low_wd_params.append(p)
                else:
                    no_wd_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": high_wd_params, "weight_decay": 2e-2},
                {"params": low_wd_params, "weight_decay": 5e-3},
                {"params": no_wd_params, "weight_decay": 0.0},
            ],
            lr=float(lr),
        )
        n_steps = max(0, int(steps))
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, n_steps), eta_min=float(lr) * 0.1
            )
            if n_steps > 0
            else None
        )

        t_chunk = min(32, n_ticks)
        max_t0 = max(1, n_ticks - t_chunk + 1)
        n_active_per_step = 3
        k_dirs = 1 + n_active_per_step  # 1 neutral + 3 active directives
        mb_envs_per_dir = 2 if n_envs >= 4 else 1
        m_total = k_dirs * mb_envs_per_dir

        # Precompute combat/utility-active (t0, env) windows for stratified sampling.
        enemy_vis_buf = ((buf_tm > 0) & (buf_tk[..., 1] > 0.5)).any(dim=-1)
        p_util_buf = buf_pi_s[..., 3] > 0.01
        site_armed_buf = (buf_so[..., 23] > 0.5) | (buf_so[..., 24] > 0.5)
        tick_active = (buf_alive & (enemy_vis_buf | p_util_buf | site_armed_buf)).any(dim=-1)
        csum_act = torch.zeros((n_ticks + 1, n_envs), device=dev, dtype=torch.int32)
        csum_act[1:] = tick_active.to(torch.int32).cumsum(dim=0)
        active_win_mask = (csum_act[t_chunk : max_t0 + t_chunk] - csum_act[:max_t0]) > 0  # (max_t0, N)
        active_envs_per_t0: list[list[int]] = [
            active_win_mask[t_idx].nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
            for t_idx in range(max_t0)
        ]
        active_t0_indices = [t_idx for t_idx, envs in enumerate(active_envs_per_t0) if envs]

        aug_alpha = 0.22 if backend_key == "ollama" else 0.08
        axis_buckets: tuple[tuple[str, ...], ...] = (
            ("stealth_walk", "aggressive_rush"),
            ("flank_b", "push_a"),
            ("flash_safety", "flash_heavy"),
            ("tight_cohesion", "wide_spread"),
        )

        final_loss = 0.0
        final_para_loss = 0.0
        final_aim_kl = 0.0
        final_fire_kl = 0.0

        for _ in range(n_steps):
            if active_t0_indices and mb_envs_per_dir >= 2 and rng.random() < 0.75:
                t0 = rng.choice(active_t0_indices)
            else:
                t0 = int(torch.randint(0, max_t0, (1,), generator=torch_gen).item())

            active_envs_here = active_envs_per_t0[t0]
            if mb_envs_per_dir >= 2 and active_envs_here:
                sampled_envs: list[int] = []
                for _d in range(k_dirs):
                    sampled_envs.append(rng.choice(active_envs_here))
                    sampled_envs.append(rng.randrange(n_envs))
                env_ids = torch.tensor(sampled_envs, device=dev, dtype=torch.long)
            else:
                env_ids = torch.randint(0, n_envs, (m_total,), generator=torch_gen).to(dev)

            # Sample 1 neutral directive (mostly non-empty neutral text so hypernet anchors it)
            # + 3 active directives (40% dynamic multi-clause L in {2,3,4}, 60% single/group).
            if neutral_nonempty_embs and rng.random() < 0.85:
                neu_emb = _augment_clause_emb(
                    rng.choice(neutral_nonempty_embs), neutral_nonempty_embs, rng, aug_alpha
                )
            else:
                neu_emb = neutral_empty_emb

            dir_embs: list[torch.Tensor] = [neu_emb]
            dir_axes_list: list[torch.Tensor] = [group_axes_t["neutral"]]
            para_embs: list[torch.Tensor] = []
            para_src_indices: list[int] = []

            for slot_idx in range(1, n_active_per_step + 1):
                if rng.random() < 0.40:
                    # Dynamic multi-clause composition (50% L=2, 35% L=3, 15% L=4)
                    r_len = rng.random()
                    target_l = 2 if r_len < 0.50 else (3 if r_len < 0.85 else 4)
                    add_neu = bool(neutral_nonempty_embs) and (rng.random() < 0.25)
                    n_ax = max(1, min(len(axis_buckets), target_l - (1 if add_neu else 0)))
                    chosen_buckets = rng.sample(axis_buckets, n_ax)
                    main_parts: list[torch.Tensor] = []
                    para_parts: list[torch.Tensor] = []
                    ax_sum = torch.zeros((len(TACTIC_AXES),), device=dev, dtype=torch.float32)
                    for bkt in chosen_buckets:
                        g_pick = rng.choice(bkt)
                        pool = grouped_embs[g_pick]
                        i1 = rng.randrange(len(pool))
                        i2 = (i1 + 1 + rng.randrange(len(pool) - 1)) % len(pool) if len(pool) >= 2 else i1
                        main_parts.append(_augment_clause_emb(pool[i1], pool, rng, aug_alpha))
                        para_parts.append(_augment_clause_emb(pool[i2], pool, rng, aug_alpha))
                        ax_sum = ax_sum + group_axes_t[g_pick]
                    if add_neu:
                        main_parts.append(
                            _augment_clause_emb(
                                rng.choice(neutral_nonempty_embs), neutral_nonempty_embs, rng, aug_alpha
                            )
                        )
                        para_parts.append(
                            _augment_clause_emb(
                                rng.choice(neutral_nonempty_embs), neutral_nonempty_embs, rng, aug_alpha
                            )
                        )
                    rng.shuffle(main_parts)
                    rng.shuffle(para_parts)
                    dir_embs.append(torch.cat(main_parts, dim=0))
                    dir_axes_list.append(ax_sum.clamp(-1.0, 1.0))
                    para_embs.append(torch.cat(para_parts, dim=0))
                    para_src_indices.append(slot_idx)
                else:
                    grp = rng.choice(active_groups)
                    pool = grouped_embs[grp]
                    i1 = rng.randrange(len(pool))
                    dir_embs.append(_augment_clause_emb(pool[i1], pool, rng, aug_alpha))
                    dir_axes_list.append(group_axes_t[grp])
                    if len(pool) >= 2:
                        i2 = (i1 + 1 + rng.randrange(len(pool) - 1)) % len(pool)
                        para_embs.append(_augment_clause_emb(pool[i2], pool, rng, aug_alpha))
                        para_src_indices.append(slot_idx)

            emb_pad, emb_mask = _pad_clause_batch(dir_embs, text_dim, dev)
            z_dirs = hypernet(emb_pad, clause_mask=emb_mask, emb_dropout=float(emb_dropout))
            z_m = z_dirs.repeat_interleave(mb_envs_per_dir, dim=0)  # (M, tactic_dim)
            vf = agent.precompute_voice_film(z_m)
            assert vf is not None

            m_logits, a_logits, s_logits = _forward_chunk(t0, t_chunk, env_ids, vf)

            sl = slice(t0, t0 + t_chunk)
            so_c = buf_so[sl][:, env_ids]
            tk_c = buf_tk[sl][:, env_ids]
            tm_c = buf_tm[sl][:, env_ids]
            rc_c = buf_rc[sl][:, env_ids].unsqueeze(2).expand(t_chunk, m_total, team_size, -1)
            sm_c = (
                compute_stance_mask(
                    so_c,
                    rc_c,
                    num_stance_acts=int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)),
                    dynamic_movement=getattr(agent, "env_dynamic_movement", None),
                )
                if use_stance_mask
                else None
            )
            nav_c = buf_nav[sl][:, env_ids] if buf_nav is not None else None
            mm_c = compute_move_mask(nav_c, rc_c) if (use_move_mask and nav_c is not None) else None
            alive_c = buf_alive[sl][:, env_ids].to(torch.float32)  # (T, M, A)
            pi_m_c = buf_pi_m[sl][:, env_ids]
            pi_a_c = buf_pi_a[sl][:, env_ids]
            pi_s_c = buf_pi_s[sl][:, env_ids]
            enemy_vis_c = ((tm_c > 0) & (tk_c[..., 1] > 0.5)).any(dim=-1)

            # Neutral slice: first mb_envs_per_dir slots -> exact KL(pi_base || pi_neutral)
            sm_neu = sm_c[:, :mb_envs_per_dir] if sm_c is not None else None
            mm_neu = mm_c[:, :mb_envs_per_dir] if mm_c is not None else None
            kl_neu_all = _forward_kl_per_agent(
                pi_m_c[:, :mb_envs_per_dir],
                pi_a_c[:, :mb_envs_per_dir],
                pi_s_c[:, :mb_envs_per_dir],
                m_logits[:, :mb_envs_per_dir],
                a_logits[:, :mb_envs_per_dir],
                s_logits[:, :mb_envs_per_dir],
                stance_mask=sm_neu,
                aim_weight=float(aim_weight),
                move_mask=mm_neu,
            )
            alive_neu = alive_c[:, :mb_envs_per_dir]
            loss_neutral = (kl_neu_all * alive_neu).sum() / alive_neu.sum().clamp_min(1.0)

            # Active slices: remaining slots -> combat-preserving tilted KL
            so_act = so_c[:, mb_envs_per_dir:]
            tk_act = tk_c[:, mb_envs_per_dir:]
            tm_act = tm_c[:, mb_envs_per_dir:]
            pi_m_act = pi_m_c[:, mb_envs_per_dir:]
            pi_a_act = pi_a_c[:, mb_envs_per_dir:]
            pi_s_act = pi_s_c[:, mb_envs_per_dir:]
            m_act = m_logits[:, mb_envs_per_dir:]
            a_act = a_logits[:, mb_envs_per_dir:]
            s_act = s_logits[:, mb_envs_per_dir:]
            sm_act = sm_c[:, mb_envs_per_dir:] if sm_c is not None else None
            mm_act = mm_c[:, mb_envs_per_dir:] if mm_c is not None else None
            alive_act = alive_c[:, mb_envs_per_dir:]
            enemy_vis_act = enemy_vis_c[:, mb_envs_per_dir:]
            w_aim_act = float(aim_weight) + 2.0 * enemy_vis_act.to(torch.float32)

            axes_active = torch.stack(dir_axes_list[1:], dim=0).repeat_interleave(mb_envs_per_dir, dim=0)
            axes_tma = axes_active.view(1, m_total - mb_envs_per_dir, 1, 4).expand(
                t_chunk, -1, team_size, -1
            )
            q_m, q_a, q_s = _build_honest_tilted_targets(
                so_act,
                tk_act,
                tm_act,
                pi_m_act,
                pi_a_act,
                pi_s_act,
                axes_tma,
                move_unit_xy,
                beta_tilt=float(beta_tilt),
                eps=0.02,
                stance_mask=sm_act,
                move_mask=mm_act,
                ego_move_frame=ego_move_frame,
            )
            kl_act_all = _forward_kl_per_agent(
                q_m,
                q_a,
                q_s,
                m_act,
                a_act,
                s_act,
                stance_mask=sm_act,
                aim_weight=w_aim_act,
                move_mask=mm_act,
            )
            loss_active = (kl_act_all * alive_act).sum() / alive_act.sum().clamp_min(1.0)

            # Combat-weighted Bernoulli fire-probability preservation loss
            s_act_masked = apply_stance_mask(s_act.float(), sm_act) if sm_act is not None else s_act.float()
            log_p_s_act = F.log_softmax(s_act_masked, dim=-1)
            p_film_s_act = log_p_s_act.exp()
            p_fire_base = pi_s_act[..., 2].float().clamp(1e-6, 1.0 - 1e-6)
            p_fire_film = p_film_s_act[..., 2].float().clamp(1e-6, 1.0 - 1e-6)
            kl_fire_bern = (
                p_fire_base * (torch.log(p_fire_base) - torch.log(p_fire_film))
                + (1.0 - p_fire_base) * (torch.log(1.0 - p_fire_base) - torch.log(1.0 - p_fire_film))
            ).clamp_min(0.0)
            w_combat = 1.0 + 4.0 * (enemy_vis_act | (pi_s_act[..., 2] > 0.15)).to(torch.float32)
            v_fire = (
                sm_act[..., 2] if sm_act is not None else torch.ones_like(alive_act, dtype=torch.bool)
            ) & (alive_act > 0.5)
            v_fire_f = v_fire.to(torch.float32)
            loss_fire = (kl_fire_bern * w_combat * v_fire_f).sum() / (w_combat * v_fire_f).sum().clamp_min(1.0)

            # Per-head directive-conditioned hinged trust-region KL(pi_base || pi_film)
            tr_kl_m, tr_kl_a, tr_kl_s = _forward_kl_components(
                pi_m_act,
                pi_a_act,
                pi_s_act,
                m_act,
                a_act,
                s_act,
                stance_mask=sm_act,
                move_mask=mm_act,
            )
            a_ag_t = axes_tma[..., 0]
            a_fb_t = axes_tma[..., 1]
            a_fs_t = axes_tma[..., 2]
            a_coh_t = axes_tma[..., 3]
            tr_aim = F.relu(tr_kl_a - 0.02)
            tau_move = 0.03 + (0.20 * a_fb_t.abs() + 0.10 * a_coh_t.abs()).clamp(0.0, 0.25)
            tr_move = F.relu(tr_kl_m - tau_move)
            tau_stance = 0.03 + 0.65 * a_ag_t.abs() + 0.08 * a_fs_t.abs()
            tr_stance = F.relu(tr_kl_s - tau_stance)
            loss_tr = (
                (4.0 * tr_aim + 2.0 * tr_move + 2.0 * tr_stance) * alive_act
            ).sum() / alive_act.sum().clamp_min(1.0)

            # Valid-tick log-prob flash_safety suppression + anti-surge guard (active + neutral)
            log_pi_u_act = torch.log(pi_s_act[..., 3].float().clamp_min(1e-6)).clamp_min(-12.0)
            v_util_act = (
                sm_act[..., 3] if sm_act is not None else torch.ones_like(alive_act, dtype=torch.bool)
            ) & (alive_act > 0.5)
            is_breacher_act = so_act[..., 10] > 0.5
            w_u = (
                1.0
                + 4.0 * (pi_s_act[..., 3] > 0.01).to(torch.float32)
                + 2.0 * is_breacher_act.to(torch.float32)
            )
            mask_fs_drop = (v_util_act & (a_fs_t > 0.2)).to(torch.float32)
            hinge_drop = F.relu(log_p_s_act[..., 3] - log_pi_u_act + 1.6 * a_fs_t)
            loss_fs_drop = (hinge_drop * w_u * mask_fs_drop).sum() / (w_u * mask_fs_drop).sum().clamp_min(1.0)

            mask_ns_act = (v_util_act & (a_fs_t >= -0.05)).to(torch.float32)
            hinge_ns_act = F.relu(log_p_s_act[..., 3] - log_pi_u_act - 0.15)

            s_neu_masked = (
                apply_stance_mask(s_logits[:, :mb_envs_per_dir].float(), sm_neu)
                if sm_neu is not None
                else s_logits[:, :mb_envs_per_dir].float()
            )
            log_p_s_neu = F.log_softmax(s_neu_masked, dim=-1)
            log_pi_u_neu = torch.log(
                pi_s_c[:, :mb_envs_per_dir][..., 3].float().clamp_min(1e-6)
            ).clamp_min(-12.0)
            v_util_neu = (
                sm_neu[..., 3] if sm_neu is not None else torch.ones_like(alive_neu, dtype=torch.bool)
            ) & (alive_neu > 0.5)
            mask_ns_neu = v_util_neu.to(torch.float32)
            hinge_ns_neu = F.relu(log_p_s_neu[..., 3] - log_pi_u_neu - 0.15)
            loss_fs_no_surge = (
                (hinge_ns_act * mask_ns_act).sum() + (hinge_ns_neu * mask_ns_neu).sum()
            ) / (mask_ns_act.sum() + mask_ns_neu.sum()).clamp_min(1.0)

            # Paraphrase consistency + training-only orthogonal axis geometry regularization
            if para_embs and paraphrase_weight > 0.0:
                p_pad, p_mask = _pad_clause_batch(para_embs, text_dim, dev)
                z_para = hypernet(p_pad, clause_mask=p_mask, emb_dropout=float(emb_dropout))
                z_src = z_dirs[para_src_indices]
                loss_para = (1.0 - F.cosine_similarity(z_src, z_para, dim=-1, eps=1e-6)).mean()
                axes_para = torch.stack([dir_axes_list[i] for i in para_src_indices], dim=0)
                z_axis_in = torch.cat([z_dirs, z_para], dim=0)
                axes_axis_tgt = torch.cat([torch.stack(dir_axes_list, dim=0), axes_para], dim=0)
            else:
                loss_para = loss_active.new_zeros(())
                z_axis_in = z_dirs
                axes_axis_tgt = torch.stack(dir_axes_list, dim=0)

            loss_axis = F.mse_loss(axis_probe(z_axis_in), axes_axis_tgt)
            loss_neu_norm = z_dirs[0].pow(2).mean()
            loss_act_norm = z_dirs[1:].pow(2).mean()

            # Tiered FiLM delta L2 regularization (stronger on upstream perception/social heads)
            attn_sq = 0.5 * ((vf.attn_scale - 1.0).pow(2).mean() + vf.attn_shift.pow(2).mean())
            soc_in_sq = 0.5 * ((vf.social_in_scale - 1.0).pow(2).mean() + vf.social_in_shift.pow(2).mean())
            soc_out_sq = 0.5 * ((vf.social_out_scale - 1.0).pow(2).mean() + vf.social_out_shift.pow(2).mean())
            actor_sq = 0.5 * ((vf.actor_scale - 1.0).pow(2).mean() + vf.actor_shift.pow(2).mean())
            film_delta_sq = (4.0 * attn_sq + 2.0 * soc_in_sq + 2.0 * soc_out_sq + 1.0 * actor_sq) / 9.0

            loss = (
                loss_active
                + float(neutral_weight) * loss_neutral
                + float(fire_weight) * loss_fire
                + float(trust_region_weight) * loss_tr
                + 0.35 * loss_fs_drop
                + 0.50 * loss_fs_no_surge
                + 1.5 * loss_axis
                + 2.0 * loss_neu_norm
                + 0.02 * loss_act_norm
                + float(paraphrase_weight) * loss_para
                + float(film_l2_weight) * film_delta_sq
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, max_norm=2.0)
            opt.step()
            if scheduler is not None:
                scheduler.step()

            final_loss = float(loss.detach().item())
            final_para_loss = float(loss_para.detach().item())
            final_aim_kl = float(
                ((tr_kl_a * alive_act).sum() / alive_act.sum().clamp_min(1.0)).detach().item()
            )
            final_fire_kl = float(
                ((kl_fire_bern * v_fire_f).sum() / v_fire_f.sum().clamp_min(1.0)).detach().item()
            )

        # ------------------------------------------------------------------
        # 4. Evaluate neutral_empty_kl (exact 0.0), neutral_text_kl & neutral_z_norm
        # ------------------------------------------------------------------
        hypernet.eval()
        with torch.no_grad():
            eval_env_ids = torch.arange(min(4, n_envs), device=dev, dtype=torch.long)
            eval_t = min(32, n_ticks)
            eval_alive = buf_alive[:eval_t, eval_env_ids].to(torch.float32)
            eval_so = buf_so[:eval_t, eval_env_ids]
            eval_rc = buf_rc[:eval_t, eval_env_ids].unsqueeze(2).expand(
                eval_t, int(eval_env_ids.shape[0]), team_size, -1
            )
            eval_sm = (
                compute_stance_mask(
                    eval_so,
                    eval_rc,
                    num_stance_acts=int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)),
                    dynamic_movement=getattr(agent, "env_dynamic_movement", None),
                )
                if use_stance_mask
                else None
            )

            eval_mm = (
                compute_move_mask(buf_nav[:eval_t, eval_env_ids], eval_rc)
                if (use_move_mask and buf_nav is not None)
                else None
            )

            bm_ev, ba_ev, bs_ev = _forward_chunk(0, eval_t, eval_env_ids, vf=None)

            z_empty, _ = hypernet.encode_text("", encoder=encoder, device=dev)
            vf_empty = agent.precompute_voice_film(z_empty)
            em_ev, ea_ev, es_ev = _forward_chunk(0, eval_t, eval_env_ids, vf=vf_empty)
            kl_empty = _kl_from_logits_per_agent(
                bm_ev, ba_ev, bs_ev, em_ev, ea_ev, es_ev, stance_mask=eval_sm, move_mask=eval_mm
            )
            neutral_empty_kl = float(
                ((kl_empty * eval_alive).sum() / eval_alive.sum().clamp_min(1.0)).item()
            )

            neutral_text_kl = 0.0
            neutral_z_norm = 0.0
            if neutral_nonempty_embs:
                z_nt = hypernet(neutral_nonempty_embs[0].unsqueeze(0))
                vf_nt = agent.precompute_voice_film(z_nt)
                nm_ev, na_ev, ns_ev = _forward_chunk(0, eval_t, eval_env_ids, vf=vf_nt)
                kl_nt = _kl_from_logits_per_agent(
                    bm_ev, ba_ev, bs_ev, nm_ev, na_ev, ns_ev, stance_mask=eval_sm, move_mask=eval_mm
                )
                neutral_text_kl = float(
                    ((kl_nt * eval_alive).sum() / eval_alive.sum().clamp_min(1.0)).item()
                )
                neu_pad, neu_mask = _pad_clause_batch(neutral_nonempty_embs, text_dim, dev)
                z_neu_all = hypernet(neu_pad, clause_mask=neu_mask)
                neutral_z_norm = float(z_neu_all.norm(dim=-1).mean().item())

        elapsed_s = float(time.perf_counter() - t_start)
        metrics: dict[str, Any] = {
            "final_loss": round(final_loss, 6),
            "neutral_empty_kl": neutral_empty_kl,
            "neutral_text_kl": round(neutral_text_kl, 6),
            "paraphrase_loss": round(final_para_loss, 6),
            "mean_aim_kl": round(final_aim_kl, 6),
            "mean_fire_kl": round(final_fire_kl, 6),
            "neutral_z_norm": round(neutral_z_norm, 6),
            "steps": n_steps,
            "elapsed_s": round(elapsed_s, 3),
            "backend": backend_key,
            "model": model,
            "trainable_params": int(trainable_param_count),
            "rollout_envs": n_envs,
            "rollout_ticks": n_ticks,
        }
        return hypernet, metrics
    finally:
        if isinstance(encoder, OllamaTextEncoder) and not encoder_unloaded:
            encoder.unload()
            encoder_unloaded = True
        for name, p in agent.named_parameters():
            if name in orig_req_grad:
                p.requires_grad_(orig_req_grad[name])
        agent.train(orig_training)
