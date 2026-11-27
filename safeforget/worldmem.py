"""WorldMemArena loader and the update/witness index of a sample."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    content: str
    is_update: bool
    original_memories: tuple[str, ...] = ()
    timestamp: str = ""
    session_id: str = ""
    memory_type: str = ""


@dataclass(frozen=True)
class QuestionRecord:
    question: str
    answer: str
    question_type: str
    evidence_memory_ids: tuple[str, ...]
    sample_id: str
    checkpoint_id: str = ""


@dataclass(frozen=True)
class WorldMemSample:
    sample_id: str
    memories: tuple[MemoryRecord, ...]
    questions: tuple[QuestionRecord, ...]
    source_path: str = ""
    domain: str = ""
    family: str = ""
    dataset: str = ""


@dataclass
class StateIndex:
    memories: list[MemoryRecord]
    retired_by: dict[str, str] = field(default_factory=dict)
    witness_by_update: dict[str, list[str]] = field(default_factory=dict)

    def candidates(self, question_type: str, policy: str) -> list[MemoryRecord]:
        """Memories of the compressed state: every memory that no later update has superseded."""
        if policy != "state_table_no_test":
            raise ValueError(f"unknown policy: {policy}")
        return [m for m in self.memories if m.memory_id not in self.retired_by]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def record_from_raw(raw: dict[str, Any]) -> MemoryRecord:
    return MemoryRecord(
        memory_id=str(raw.get("memory_id", "")),
        content=str(raw.get("memory_content", "")),
        is_update=_as_bool(raw.get("is_update")),
        original_memories=tuple(str(x) for x in raw.get("original_memories", []) or []),
        timestamp=str(raw.get("timestamp", "")),
        session_id=str(raw.get("_session_id", "")),
        memory_type=str(raw.get("memory_type", "")),
    )


def _best_prior_match(original_text: str, prior: list[MemoryRecord], used: set[str]) -> str | None:
    original_tokens = tokenize(original_text)
    if not original_tokens:
        return None
    best_id = None
    best_score = 0.0
    for memory in prior:
        if memory.memory_id in used:
            continue
        memory_tokens = tokenize(memory.content)
        if not memory_tokens:
            continue
        overlap = len(original_tokens & memory_tokens)
        score = overlap / max(1, len(original_tokens | memory_tokens))
        if score > best_score:
            best_score = score
            best_id = memory.memory_id
    return best_id if best_score > 0 else None


def build_state_index_from_records(raw_records: list[dict[str, Any]] | list[MemoryRecord]) -> StateIndex:
    records = [r if isinstance(r, MemoryRecord) else record_from_raw(r) for r in raw_records]
    index = StateIndex(memories=records)
    seen: list[MemoryRecord] = []
    retired_used: set[str] = set()

    for record in records:
        if record.is_update:
            witnesses: list[str] = []
            for original in record.original_memories:
                match = _best_prior_match(original, seen, retired_used)
                if match is not None:
                    index.retired_by[match] = record.memory_id
                    retired_used.add(match)
                    witnesses.append(match)
            if witnesses:
                index.witness_by_update[record.memory_id] = witnesses
        seen.append(record)
    return index


def _iter_memory_records(sample_obj: dict[str, Any]) -> list[MemoryRecord]:
    records: list[MemoryRecord] = []
    for block in sample_obj.get("memory_points", []) or []:
        for raw in block.get("memory_points", []) or []:
            record = record_from_raw(raw)
            if record.memory_id:
                records.append(record)
    return records


def _iter_questions(sample_obj: dict[str, Any]) -> list[QuestionRecord]:
    sample_id = str(sample_obj.get("sample_id", ""))
    questions: list[QuestionRecord] = []
    for checkpoint in sample_obj.get("qa_checkpoints", []) or []:
        checkpoint_id = str(checkpoint.get("checkpoint_id", ""))
        for raw_q in checkpoint.get("questions", []) or []:
            evidence_ids = []
            for evidence in raw_q.get("evidence", []) or []:
                memory_id = evidence.get("memory_id")
                if memory_id:
                    evidence_ids.append(str(memory_id))
            if not evidence_ids:
                continue
            questions.append(
                QuestionRecord(
                    question=str(raw_q.get("question", "")),
                    answer=str(raw_q.get("answer", "")),
                    question_type=str(raw_q.get("question_type_abbrev") or raw_q.get("question_type") or "unknown"),
                    evidence_memory_ids=tuple(evidence_ids),
                    sample_id=sample_id,
                    checkpoint_id=checkpoint_id,
                )
            )
    return questions


def load_worldmem_samples(root: Path, small_only: bool = True) -> list[WorldMemSample]:
    root = Path(root)
    from safeforget.manifest import sample_metadata_from_path

    small_ids: set[str] | None = None
    small_path = root / "small_ids.json"
    if small_only and small_path.exists():
        small_ids = set(json.loads(small_path.read_text(encoding="utf-8")))

    samples: list[WorldMemSample] = []
    for path in sorted(root.rglob("*.json")):
        if path.name == "small_ids.json" or ".cache" in path.parts:
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        sample_id = str(obj.get("sample_id", ""))
        if small_ids is not None and sample_id not in small_ids:
            continue
        metadata = sample_metadata_from_path(root, path)
        samples.append(
            WorldMemSample(
                sample_id=sample_id,
                memories=tuple(_iter_memory_records(obj)),
                questions=tuple(_iter_questions(obj)),
                source_path=metadata["source_path"],
                domain=metadata["domain"],
                family=metadata["family"],
                dataset=metadata["dataset"],
            )
        )
    return samples


def build_state_index(sample: WorldMemSample) -> StateIndex:
    return build_state_index_from_records(list(sample.memories))
