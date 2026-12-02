"""Thread-level clue continuation for the inspection desk.

A lookup may be a fresh report, a short follow-up to the same inspection
sheet, or an explicit move to another fault.  This module keeps the decision
and the clue pack used by the ordinary retrieval pipeline explicit and
explainable.  Storage itself remains in :mod:`liftlex.journal`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .schema import phrase, terms


CLUE_SCHEMA = 1

# Explicitly leaving the previous fault/place.  The markers are intentionally
# phrase-level: a bare “又” is recurrence, while “转查/改查/另查” changes topic.
SWITCH_PATTERN = re.compile(
    r"(?:转查|改查|另查|换查|改报|另报|转去|转到|切换到?|换个?查|"
    r"排查另一|去查另一|另一处|另外一处|另一台|另一个?故障|"
    r"新的?故障|不同故障|换了?个?故障)"
)

# Short utterances which refer back to something already discussed.
CONTINUATION_PATTERN = re.compile(
    r"(?:又|再|还|仍然|依然|依旧|继续|接着|还是|同样|照旧|"
    r"上次|刚才|前述|上述|前面|之前|这个|那个|它)"
)

# The second bullet in the requirement: a turn which only supplies readings.
READING_PATTERN = re.compile(
    r"(?:读数|读值|补读|补报|补录|录入|填报|测量值|数值|数据|复测|更新读数|读数更新)"
)

NEGATION_MARKERS = ("无", "未见", "没有", "未", "不", "without", "no")

# Colloquial fault wording is not always tokenized by the standard-library
# tokenizer.  Sound/noise and vibration are treated as one symptom family.
SYMPTOM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("响", "响声", "声响", "异响", "噪音", "噪声", "声音", "嗡", "嗡嗡", "啸叫",
     "振动", "震动", "抖动", "抖", "vibration"),
    ("磨耗", "磨损", "磨", "wear"),
    ("卡滞", "卡住", "卡死", "卡"),
    ("松动", "松脱", "松"),
    ("偏斜", "跑偏", "偏移", "偏"),
    ("过热", "发热", "温度高", "热"),
    ("泄漏", "漏油", "漏"),
)

# Turn-management words are useful for the decision but are not fault clues to
# persist into the next recall pack.
DISCOURSE_TERMS = {
    "补读数", "读数", "读值", "补读", "补报", "补录", "录入", "填报", "测量",
    "测量值", "数值", "数据", "复测", "更新", "读数更新", "更新读数",
}


@dataclass(frozen=True, slots=True)
class ContinuationDecision:
    decision: str
    reason: str
    reuse: bool
    inherited_clues: tuple[str, ...]
    current_clues: tuple[str, ...]
    effective_clues: tuple[str, ...]
    source: dict[str, Any]
    future_utterances: int = 0

    def to_trace(self, thread: str | None, as_of: int) -> dict[str, Any]:
        inherited = list(self.inherited_clues)
        return {
            "thread": thread,
            "decision": self.decision,
            "reason": self.reason,
            "reuse_previous_clues": self.reuse,
            "used_previous_clues": self.reuse,
            "inherited_clues": inherited,
            "clues": inherited,
            "carried_clues": inherited,
            "current_clues": list(self.current_clues),
            "effective_clues": list(self.effective_clues),
            "source": self.source,
            "source_at": self.source.get("at"),
            "as_of": as_of,
            "cutoff_at": as_of,
            "excluded_future_utterances": self.future_utterances,
        }


def compact_text(value: str) -> str:
    """Normalize and remove whitespace/punctuation for terse-turn detection."""
    return re.sub(r"[\s\W_]+", "", phrase(value), flags=re.UNICODE)


def parse_clue_pack(value: Any) -> dict[str, Any]:
    """Read either the plain space-joined clue string or a JSON clue pack."""
    data: dict[str, Any] = {}
    if isinstance(value, dict):
        data = dict(value)
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        if text.startswith(("{", "[")):
            try:
                loaded = json.loads(text)
                data = loaded if isinstance(loaded, dict) else {"terms": loaded}
            except json.JSONDecodeError:
                data = {"clue": text}
        else:
            data = {"clue": text}

    raw_terms = data.get("terms") or data.get("clue_terms") or data.get("clues") or ()
    if isinstance(raw_terms, str):
        prior_terms = terms(raw_terms)
    else:
        prior_terms = tuple(
            dict.fromkeys(str(item).strip() for item in raw_terms if str(item).strip())
        )
    clue_text = data.get("clue")
    if isinstance(clue_text, str) and not prior_terms:
        prior_terms = terms(clue_text)
    return {
        "terms": tuple(dict.fromkeys(prior_terms)),
        "clue_text": clue_text if isinstance(clue_text, str) else " ".join(prior_terms),
        "query": data.get("query") or data.get("utterance") or "",
        "at": data.get("at"),
    }


def symptom_groups_present(text: str) -> set[int]:
    present: set[int] = set()
    for index, group in enumerate(SYMPTOM_GROUPS):
        if any(word in text for word in group):
            present.add(index)
    return present


def compatible_with_previous(text: str, memory: dict[str, Any]) -> bool:
    current_groups = symptom_groups_present(text)
    if not current_groups:
        return True
    haystack = f"{memory.get('clue_text', '')} {' '.join(memory.get('terms', ()))}".casefold()
    for index in current_groups:
        if any(word.casefold() in haystack for word in SYMPTOM_GROUPS[index]):
            return True
    return False


def _facts_are_readings(facts: dict[str, Any]) -> bool:
    measurement_fields = {
        "minimum_run", "route_grade", "max_overhaul_delay", "maximum_wear",
        "minimum_depth", "reference_pulse", "min_hits", "target_support_height",
        "max_skew", "required_visit_hours", "expected_share", "max_issue_age",
        "min_annexes", "min_inspection_coverage", "work_ticket_deadline",
        "max_response_days", "max_location_error", "spare_diam", "min_motion_markers",
    }
    return bool(measurement_fields.intersection(facts or {}))


def decide(frame: Any) -> ContinuationDecision:
    demand = frame.demand
    thread = demand.thread
    current_clues = tuple(frame.fault_terms)
    future_count = int((frame.prior_findings or {}).get("future_utterances", 0) or 0)
    source_row = frame.prior_findings or {}
    source = {
        "lookup_id": source_row.get("lookup_id") or source_row.get("id"),
        "at": source_row.get("search_at"),
        "scope": source_row.get("scope", demand.scope),
    }

    if not thread:
        return ContinuationDecision(
            "disabled", "no_thread", False, (), current_clues, current_clues, {}, 0
        )

    memory = parse_clue_pack(source_row.get("clue"))
    prior_clues = memory["terms"]
    if not prior_clues and not memory["query"]:
        reason = "future_history_excluded" if future_count else "first_turn"
        decision_name = "clock_cutoff" if future_count else "new_thread"
        return ContinuationDecision(
            decision_name, reason, False, (), current_clues, current_clues, source, future_count
        )

    cleaned = frame.inspection_trace.get("rewritten") or demand.query
    current_text = phrase(str(cleaned))
    core = compact_text(current_text)
    current_set = set(current_clues)
    prior_set = set(prior_clues)
    overlap = tuple(term for term in prior_clues if term in current_set)
    short_turn = len(core) <= 12
    has_continuation_marker = bool(CONTINUATION_PATTERN.search(current_text))
    has_reading_marker = bool(READING_PATTERN.search(current_text))
    reading_update = (
        bool(frame.inspection_trace.get("quantities"))
        or has_reading_marker
        or (_facts_are_readings(demand.inspection_facts) and short_turn)
    )

    if SWITCH_PATTERN.search(current_text):
        return ContinuationDecision(
            "switch_topic", "explicit_topic_switch", False, (), current_clues,
            current_clues, source, future_count,
        )

    if overlap:
        inherited = tuple(term for term in prior_clues if term not in current_set)
        effective = tuple(dict.fromkeys((*current_clues, *inherited)))
        return ContinuationDecision(
            "reuse_previous_clues", "lexical_overlap", True, inherited,
            current_clues, effective, source, future_count,
        )

    compatible = compatible_with_previous(current_text, memory)
    introduces_new_symptom = bool(symptom_groups_present(current_text)) and not compatible

    if reading_update and not introduces_new_symptom:
        inherited = prior_clues
        effective = tuple(dict.fromkeys((*current_clues, *inherited)))
        return ContinuationDecision(
            "reuse_previous_clues", "reading_update", True, inherited,
            current_clues, effective, source, future_count,
        )

    if has_continuation_marker and short_turn and not introduces_new_symptom:
        reason = "symptom_alias_continuation" if symptom_groups_present(current_text) else "anaphoric_followup"
        inherited = prior_clues
        effective = tuple(dict.fromkeys((*current_clues, *inherited)))
        return ContinuationDecision(
            "reuse_previous_clues", reason, True, inherited,
            current_clues, effective, source, future_count,
        )

    if short_turn and compatible and (has_continuation_marker or reading_update):
        inherited = prior_clues
        effective = tuple(dict.fromkeys((*current_clues, *inherited)))
        return ContinuationDecision(
            "reuse_previous_clues", "compatible_terse_turn", True, inherited,
            current_clues, effective, source, future_count,
        )

    # A terse report which introduces an incompatible symptom is treated as a
    # new fault rather than letting the old clue pack distort recall/ranking.
    return ContinuationDecision(
        "new_fault_report", "incompatible_new_symptom" if introduces_new_symptom else "no_continuation_signal",
        False, (), current_clues, current_clues, source, future_count,
    )


def apply_thread_clues(frame: Any) -> ContinuationDecision | None:
    """Apply the thread decision to ``frame`` and publish an explainable trace."""
    if not frame.demand.thread:
        return None
    decision = decide(frame)
    if decision.reuse:
        frame.fault_terms = tuple(dict.fromkeys(decision.effective_clues))[:64]
        frame.internal["thread_inherited_clues"] = decision.inherited_clues
    trace = decision.to_trace(frame.demand.thread, frame.demand.at)
    frame.inspection_trace["thread_continuity"] = trace
    # Compatibility aliases for callers using the request/field vocabulary.
    frame.inspection_trace["continuity"] = trace
    frame.inspection_trace["thread"] = trace
    frame.inspection_trace["thread_clues"] = list(trace["inherited_clues"])
    frame.inspection_trace["inherited_clues"] = list(trace["inherited_clues"])
    return decision


def positive_clue_terms(frame: Any) -> tuple[str, ...]:
    """Build the compact clue pack to persist for the next turn."""
    negated = {phrase(item).casefold() for item in frame.inspection_trace.get("negated", ()) or ()}
    markers = {phrase(item).casefold() for item in NEGATION_MARKERS}
    positive: list[str] = []
    for term in frame.fault_terms:
        normalized = phrase(term).casefold()
        if normalized in DISCOURSE_TERMS or normalized in markers or normalized in negated:
            continue
        # Compound negations are stored as one Chinese token (for example
        # “无振动”); the negation scope has already identified “振动”.
        if any(marker in term.casefold() for marker in NEGATION_MARKERS) and any(
            label in term for label in frame.inspection_trace.get("negated", ()) or ()
        ):
            continue
        # A switch phrase such as “明确转查另一处” is turn management, not a
        # reusable fault clue; the separate location/symptom tokens survive.
        if SWITCH_PATTERN.search(term) or READING_PATTERN.search(term):
            continue
        if term not in positive:
            positive.append(term)
    return tuple(positive[:40])


def remember_current_clues(frame: Any) -> str | None:
    """Set the private journal clue value for the current lookup."""
    if not frame.demand.thread:
        return None
    clues = positive_clue_terms(frame)
    clue_value = " ".join(clues)
    frame.inspection_trace["remember"] = clue_value
    trace = frame.inspection_trace.get("thread_continuity")
    if isinstance(trace, dict):
        trace["remembered_clues"] = list(clues)
    return clue_value


def annotate_results(frame: Any) -> None:
    """Add the carried-clue explanation to delivered cards."""
    trace = frame.inspection_trace.get("thread_continuity")
    if not trace or not trace.get("reuse_previous_clues"):
        return
    inherited = tuple(trace.get("inherited_clues", ()))
    for packet in frame.check_cards:
        ref = packet.get("check_card") or packet.get("ref")
        candidate = frame.candidate_cards.get(ref) if ref else None
        matched = set((candidate.inspection_facts or {}).get("matched", ()) or ()) if candidate else set()
        used = [clue for clue in inherited if clue in matched]
        explanation = {
            "thread": trace.get("thread"),
            "decision": trace.get("decision"),
            "reason": trace.get("reason"),
            "inherited_clues": list(inherited),
            "matched_inherited_clues": used,
            "source_at": (trace.get("source") or {}).get("at"),
        }
        packet["thread_continuity"] = explanation
        # Business-facing aliases for callers which inspect a card directly.
        packet["thread_clues"] = list(inherited)
        packet["carried_clues"] = list(inherited)
        packet["inherited_clues"] = list(inherited)
        packet["clues"] = list(inherited)
