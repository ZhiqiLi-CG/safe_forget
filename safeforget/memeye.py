"""MemEye loader, the retrieval policies, and clue-retrieval evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from typing import Any

from safeforget.retrieval import evidence_metrics, rank_memories
from safeforget.worldmem import MemoryRecord

MEMEYE_POLICIES = ("text_only", "caption_only", "caption_augmented", "channel_rrf", "recent_rounds")


@dataclass(frozen=True)
class MemEyeRound:
    scene_id: str
    round_id: str
    session_id: str
    date: str
    order: int
    user: str
    assistant: str
    image_captions: tuple[str, ...] = ()
    image_ids: tuple[str, ...] = ()
    image_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemEyeOptionSet:
    options: dict[str, str]
    answer: str


@dataclass(frozen=True)
class MemEyeQuestion:
    scene_id: str
    question_id: str
    question: str
    answer: str
    tags: tuple[str, ...]
    session_ids: tuple[str, ...]
    clue_round_ids: tuple[str, ...]
    option_sets: tuple[MemEyeOptionSet, ...] = ()


@dataclass(frozen=True)
class MemEyeScene:
    scene_id: str
    rounds: tuple[MemEyeRound, ...]
    questions: tuple[MemEyeQuestion, ...]


@dataclass(frozen=True)
class MemEyeClueResult:
    policy_metrics: dict[str, dict[str, float]]
    tag_metrics: dict[str, dict[str, dict[str, float]]]
    traces: list[dict[str, Any]]


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, list):
        return tuple(str(item) for item in value if str(item))
    if isinstance(value, tuple):
        return tuple(str(item) for item in value if str(item))
    text = str(value)
    return (text,) if text else ()


def _flatten_tags(value: Any) -> tuple[str, ...]:
    tags: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
            return
        text = str(item).strip()
        if text:
            tags.append(text)

    visit(value)
    return tuple(dict.fromkeys(tags))


def _scene_paths(root: Path, include_open: bool, include_concat: bool) -> list[Path]:
    paths: list[Path] = []
    for path in sorted(root.glob("*.json")):
        name = path.stem
        if not include_open and name.endswith("_Open"):
            continue
        if not include_concat and name.startswith("concat_"):
            continue
        paths.append(path)
    return paths


def _rounds_from_scene(scene_id: str, obj: dict[str, Any]) -> tuple[MemEyeRound, ...]:
    rounds: list[MemEyeRound] = []
    order = 0
    for session in obj.get("multi_session_dialogues", []) or []:
        session_id = str(session.get("session_id", ""))
        date = str(session.get("date", ""))
        for raw_round in session.get("dialogues", []) or []:
            round_id = str(raw_round.get("round", ""))
            if not round_id:
                continue
            order += 1
            rounds.append(
                MemEyeRound(
                    scene_id=scene_id,
                    round_id=round_id,
                    session_id=session_id,
                    date=date,
                    order=order,
                    user=str(raw_round.get("user", "")),
                    assistant=str(raw_round.get("assistant", "")),
                    image_captions=_as_tuple(raw_round.get("image_caption")),
                    image_ids=_as_tuple(raw_round.get("image_id")),
                    image_paths=_as_tuple(raw_round.get("input_image")),
                )
            )
    return tuple(rounds)


def _option_sets_from_raw(raw_q: dict[str, Any]) -> tuple[MemEyeOptionSet, ...]:
    option_sets: list[MemEyeOptionSet] = []
    for raw_options in raw_q.get("options", []) or []:
        if not isinstance(raw_options, dict):
            continue
        options = {letter: str(raw_options.get(letter, "")) for letter in ("A", "B", "C", "D") if str(raw_options.get(letter, ""))}
        answer = str(raw_options.get("answer", "")).strip().upper()
        if len(options) == 4 and answer in options:
            option_sets.append(MemEyeOptionSet(options=options, answer=answer))
    return tuple(option_sets)


def _questions_from_scene(scene_id: str, obj: dict[str, Any]) -> tuple[MemEyeQuestion, ...]:
    questions: list[MemEyeQuestion] = []
    for raw_q in obj.get("human-annotated QAs", []) or []:
        clue_ids = _as_tuple(raw_q.get("clue"))
        if not clue_ids:
            continue
        question_id = str(raw_q.get("question_id", ""))
        question = str(raw_q.get("question", ""))
        if not question_id or not question:
            continue
        questions.append(
            MemEyeQuestion(
                scene_id=scene_id,
                question_id=question_id,
                question=question,
                answer=str(raw_q.get("answer", "")),
                tags=_flatten_tags(raw_q.get("point")),
                session_ids=_as_tuple(raw_q.get("session_id")),
                clue_round_ids=clue_ids,
                option_sets=_option_sets_from_raw(raw_q),
            )
        )
    return tuple(questions)


def load_memeye_scenes(root: Path, include_open: bool = False, include_concat: bool = False) -> list[MemEyeScene]:
    root = Path(root)
    scenes: list[MemEyeScene] = []
    for path in _scene_paths(root, include_open=include_open, include_concat=include_concat):
        obj = json.loads(path.read_text(encoding="utf-8"))
        scene_id = path.stem
        scenes.append(
            MemEyeScene(
                scene_id=scene_id,
                rounds=_rounds_from_scene(scene_id, obj),
                questions=_questions_from_scene(scene_id, obj),
            )
        )
    return scenes


def _content_for_policy(round_: MemEyeRound, policy: str) -> str:
    text = " ".join(part for part in (round_.user, round_.assistant) if part)
    captions = " ".join(round_.image_captions)
    if policy == "text_only":
        return text
    if policy == "caption_only":
        return captions
    if policy == "caption_augmented":
        return " ".join(part for part in (text, captions) if part)
    raise ValueError(f"unknown MemEye policy: {policy}")


def _memory_records(rounds: tuple[MemEyeRound, ...], policy: str) -> list[MemoryRecord]:
    records: list[MemoryRecord] = []
    for round_ in rounds:
        records.append(
            MemoryRecord(
                memory_id=round_.round_id,
                content=_content_for_policy(round_, policy),
                is_update=False,
                timestamp=f"{round_.date} {round_.order:06d}",
                session_id=round_.session_id,
                memory_type=round_.scene_id,
            )
        )
    return records


def _reciprocal_rank_fusion(rankings: list[list[str]], weights: list[float], k: int) -> list[str]:
    scores: dict[str, float] = {}
    for weight, ranking in zip(weights, rankings):
        for rank, round_id in enumerate(ranking[:k], start=1):
            scores[round_id] = scores.get(round_id, 0.0) + weight / (60.0 + rank)
    return [
        round_id
        for round_id, _ in sorted(scores.items(), key=lambda item: (item[1], item[0]), reverse=True)[:k]
    ]


def _recent_round_ids(rounds: tuple[MemEyeRound, ...], k: int) -> list[str]:
    ordered = sorted(rounds, key=lambda item: (item.date, item.order, item.round_id), reverse=True)
    return [round_.round_id for round_ in ordered[:k]]


def _aggregate(rows: list[dict[str, float]], candidate_counts: list[int] | None = None) -> dict[str, float]:
    keys = ("hit_at_k", "recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")
    if not rows:
        return {"n": 0.0, **{key: 0.0 for key in keys}, "avg_candidates": 0.0}
    return {
        "n": float(len(rows)),
        **{key: mean(row[key] for row in rows) for key in keys},
        "avg_candidates": mean(candidate_counts or [0]),
    }


def _rank_round_ids_for_policy(rounds: tuple[MemEyeRound, ...], question: MemEyeQuestion, policy: str, k: int) -> tuple[list[str], int]:
    memories_by_policy = {
        mode: _memory_records(rounds, mode)
        for mode in ("text_only", "caption_only", "caption_augmented")
    }
    if policy == "recent_rounds":
        return _recent_round_ids(rounds, k), len(rounds)
    if policy == "channel_rrf":
        rankings = [
            rank_memories(question.question, memories_by_policy["caption_only"], k=k),
            rank_memories(question.question, memories_by_policy["text_only"], k=k),
            rank_memories(question.question, memories_by_policy["caption_augmented"], k=k),
        ]
        return _reciprocal_rank_fusion(rankings, [2.0, 1.0, 1.0], k=k), len(rounds)
    if policy not in {"text_only", "caption_only", "caption_augmented"}:
        raise ValueError(f"unknown MemEye policy: {policy}")
    candidates = memories_by_policy[policy]
    return rank_memories(question.question, candidates, k=k), len(candidates)


def memeye_retrieval_context(rounds: tuple[MemEyeRound, ...], question: MemEyeQuestion, policy: str, k: int = 5) -> tuple[list[str], str]:
    predicted, _candidate_count = _rank_round_ids_for_policy(rounds, question, policy, k)
    by_id = {round_.round_id: round_ for round_ in rounds}
    blocks: list[str] = []
    for round_id in predicted:
        round_ = by_id.get(round_id)
        if round_ is None:
            continue
        captions = " ".join(round_.image_captions)
        block = "\n".join(
            part for part in (
                f"[{round_.round_id}]",
                f"Date: {round_.date}" if round_.date else "",
                f"User: {round_.user}" if round_.user else "",
                f"Assistant: {round_.assistant}" if round_.assistant else "",
                f"Images: {captions}" if captions else "",
            ) if part
        )
        blocks.append(block)
    return predicted, "\n\n".join(blocks)


def evaluate_memeye_clue_retrieval(
    rounds: tuple[MemEyeRound, ...],
    questions: tuple[MemEyeQuestion, ...],
    k: int = 5,
) -> MemEyeClueResult:
    policy_rows: dict[str, list[dict[str, float]]] = {policy: [] for policy in MEMEYE_POLICIES}
    policy_candidate_counts: dict[str, list[int]] = {policy: [] for policy in MEMEYE_POLICIES}
    tag_rows: dict[str, dict[str, list[dict[str, float]]]] = {policy: {} for policy in MEMEYE_POLICIES}
    traces: list[dict[str, Any]] = []

    memories_by_policy = {
        policy: _memory_records(rounds, policy)
        for policy in ("text_only", "caption_only", "caption_augmented")
    }

    for question in questions:
        gold_ids = list(question.clue_round_ids)
        for policy in MEMEYE_POLICIES:
            if policy == "recent_rounds":
                predicted = _recent_round_ids(rounds, k)
                candidate_count = len(rounds)
            elif policy == "channel_rrf":
                rankings = [
                    rank_memories(question.question, memories_by_policy["caption_only"], k=k),
                    rank_memories(question.question, memories_by_policy["text_only"], k=k),
                    rank_memories(question.question, memories_by_policy["caption_augmented"], k=k),
                ]
                predicted = _reciprocal_rank_fusion(rankings, [2.0, 1.0, 1.0], k=k)
                candidate_count = len(rounds)
            else:
                candidates = memories_by_policy[policy]
                predicted = rank_memories(question.question, candidates, k=k)
                candidate_count = len(candidates)

            metrics = evidence_metrics(predicted, gold_ids, k=k)
            policy_rows[policy].append(metrics)
            policy_candidate_counts[policy].append(candidate_count)
            for tag in question.tags:
                tag_rows[policy].setdefault(tag, []).append(metrics)
            traces.append(
                {
                    "scene_id": question.scene_id,
                    "question_id": question.question_id,
                    "tags": list(question.tags),
                    "policy": policy,
                    "question": question.question,
                    "gold_round_ids": gold_ids,
                    "predicted_round_ids": predicted,
                    "metrics": metrics,
                    "candidate_count": candidate_count,
                }
            )

    return MemEyeClueResult(
        policy_metrics={
            policy: _aggregate(policy_rows[policy], policy_candidate_counts[policy])
            for policy in MEMEYE_POLICIES
        },
        tag_metrics={
            policy: {
                tag: _aggregate(rows)
                for tag, rows in sorted(policy_tag_rows.items())
            }
            for policy, policy_tag_rows in tag_rows.items()
        },
        traces=traces,
    )


def flatten_memeye_scenes(scenes: list[MemEyeScene]) -> tuple[tuple[MemEyeRound, ...], tuple[MemEyeQuestion, ...]]:
    rounds: list[MemEyeRound] = []
    questions: list[MemEyeQuestion] = []
    for scene in scenes:
        rounds.extend(scene.rounds)
        questions.extend(scene.questions)
    return tuple(rounds), tuple(questions)


def evaluate_memeye_scenes(scenes: list[MemEyeScene], k: int = 5) -> MemEyeClueResult:
    traces: list[dict[str, Any]] = []
    for scene in scenes:
        result = evaluate_memeye_clue_retrieval(scene.rounds, scene.questions, k=k)
        traces.extend(result.traces)

    policy_rows: dict[str, list[dict[str, float]]] = {policy: [] for policy in MEMEYE_POLICIES}
    policy_candidate_counts: dict[str, list[int]] = {policy: [] for policy in MEMEYE_POLICIES}
    tag_rows: dict[str, dict[str, list[dict[str, float]]]] = {policy: {} for policy in MEMEYE_POLICIES}

    for row in traces:
        policy = row["policy"]
        metrics = row["metrics"]
        policy_rows[policy].append(metrics)
        policy_candidate_counts[policy].append(int(row["candidate_count"]))
        for tag in row["tags"]:
            tag_rows[policy].setdefault(tag, []).append(metrics)

    return MemEyeClueResult(
        policy_metrics={
            policy: _aggregate(policy_rows[policy], policy_candidate_counts[policy])
            for policy in MEMEYE_POLICIES
        },
        tag_metrics={
            policy: {
                tag: _aggregate(rows)
                for tag, rows in sorted(policy_tag_rows.items())
            }
            for policy, policy_tag_rows in tag_rows.items()
        },
        traces=traces,
    )
