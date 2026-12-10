#!/usr/bin/env python3
"""
*.ir3.jsonl -> Batch Embeddings + IBF Precomputation -> Local(NumPy) / pgvector Index
-> Hybrid Retrieval + Residual Step Search + Universal Type Filter + Exam-level Bayesian Re-ranking
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from env_utils import env_bool, env_int, env_str, load_env_file
from matcher_web_ui import MatcherMonitor, create_matcher_web_server


# =============================================================================
# 1. 설정 및 출력 스키마
# =============================================================================

STEP_WEIGHT_MAP: dict[str, float] = {
    "core": 1.0,
    "supporting": 0.55,
    "routine": 0.15,
}

VerdictType = Literal[
    "SINGLE_SOURCE",        # 단일 출처 확정
    "MULTI_SOURCE_COMBO",   # 다중 출처 조합 변형
    "UNIVERSAL_TYPE",       # 보편 유형 (단일 출처 지목 보류)
    "ORIGINAL_OR_UNKNOWN",  # 자체 출제 / DB 외
]


class StepMatchDetail(BaseModel):
    query_step_id: str
    query_lemma: str
    weight_hint: str
    matched_doc_id: Optional[str] = None
    matched_item_key: Optional[str] = None
    matched_step_id: Optional[str] = None
    matched_lemma: Optional[str] = None
    similarity: float = 0.0
    step_ibf: float = 1.0


class SourceCandidate(BaseModel):
    doc_id: str
    item_key: str
    section: Optional[str] = None
    problem_number: Optional[str] = None
    surface_score: float = Field(..., description="Layer 1 + Layer 3 표면·지문 계승도 (0~1)")
    logic_score: float = Field(..., description="Layer 2 DAG 가중 최대 유사도 (0~1)")
    raw_combined_score: float = Field(..., description="베이즈 보정 전 종합 점수")
    final_score: float = Field(..., description="베이즈 보정 후 최종 점수")
    avg_ibf: float = Field(..., description="매칭 단계·지문의 평균 역교재빈도")
    covered_core_steps: int = 0


class TransformationDiff(BaseModel):
    operators: list[str] = Field(
        default_factory=list,
        description="변형 연산자 태그 (예: 수치_변형, 역발상_입출력치환, 조건_강화, 다중단계_결합, 표현양식_전환)"
    )
    surface_changes: str
    logic_changes: str
    summary: str


class MatchResult(BaseModel):
    query_doc_id: str
    query_item_key: str
    verdict: VerdictType
    confidence: float
    surface_inheritance: float
    logic_preservation: float
    avg_ibf: float
    cross_book_margin: float
    bayesian_applied: bool = False
    primary_sources: list[SourceCandidate] = Field(
        default_factory=list,
        description="SINGLE_SOURCE면 1개, MULTI_SOURCE_COMBO면 2~3개, UNIVERSAL/UNKNOWN이면 참고 후보"
    )
    combo_gain: float = Field(0.0, description="단일 최고점 대비 조합 변형 점수 상승폭")
    step_alignments: list[StepMatchDetail] = Field(default_factory=list)
    runner_up_other_books: list[SourceCandidate] = Field(default_factory=list)
    transformation_diff: Optional[TransformationDiff] = None


# =============================================================================
# 2. 유틸리티: IR 텍스트 직렬화, Sparse 지문, JSON 복구, 배치 임베딩
# =============================================================================

def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def reset_jsonl(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def extract_json_text(raw: str) -> str:
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence_match:
        text = fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def repair_invalid_json_escapes(json_str: str) -> str:
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", json_str)


def parse_json_resilient(raw: str) -> dict:
    json_str = extract_json_text(raw)
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return json.loads(repair_invalid_json_escapes(json_str))


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat.astype(np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (mat / norms).astype(np.float32)


def normalize_token(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", "", s)
    return s


def build_layer1_text(record: dict) -> str:
    l1 = record["ir"]["layer1_slots"]
    parts = [
        f"단원: {l1.get('domain', '')}",
        f"형식: {l1.get('question_format', '')}",
        f"요약: {l1.get('canonical_problem_summary', '')}",
        f"대상: {'; '.join(l1.get('objects', []))}",
        f"조건: {'; '.join(l1.get('conditions', []))}",
        f"목표: {l1.get('target', '')}",
    ]
    return "\n".join(parts)


def build_layer3_text(record: dict) -> str:
    l3 = record["ir"]["layer3_fingerprints"]
    parts = [
        f"정규화수식: {'; '.join(l3.get('symbolic_canonical_forms', []))}",
        f"수학불변량: {'; '.join(l3.get('mathematical_invariants', []))}",
        f"도형위상: {'; '.join(l3.get('geometric_topology', []))}",
        f"미세지문: {'; '.join(l3.get('micro_fingerprints', []))}",
        f"개념태그: {', '.join(l3.get('concept_tags', []))}",
    ]
    return "\n".join(parts)


def build_step_text(step: dict) -> str:
    math_part = f" | 수식: {step['canonical_math']}" if step.get("canonical_math") else ""
    return f"{step.get('lemma_title', '')} | {step.get('action', '')}{math_part}"


def extract_sparse_fingerprints(record: dict) -> list[str]:
    l3 = record["ir"]["layer3_fingerprints"]
    tokens: list[str] = []
    for field in ("symbolic_canonical_forms", "geometric_topology", "micro_fingerprints"):
        for val in l3.get(field, []):
            tok = normalize_token(val)
            if tok:
                tokens.append(f"{field[:3]}:{tok}")
    for tag in l3.get("concept_tags", []):
        tok = normalize_token(tag)
        if tok:
            tokens.append(f"tag:{tok}")
    return sorted(set(tokens))


def build_embed_batches(
    texts: list[str],
    batch_size: int = 64,
    max_batch_chars: int = 8000,
    max_text_chars: int = 4000,
) -> list[list[str]]:
    """항목 수(batch_size)와 요청당 총 문자 수(max_batch_chars)를 모두 만족하도록 배치 분할."""
    if not texts:
        return []

    eff_text_limit = max_text_chars
    if max_batch_chars > 0 and (eff_text_limit <= 0 or eff_text_limit > max_batch_chars):
        eff_text_limit = max_batch_chars

    batches: list[list[str]] = []
    cur_batch: list[str] = []
    cur_chars = 0

    for raw in texts:
        item = raw.strip() or "empty"
        if eff_text_limit > 0 and len(item) > eff_text_limit:
            item = item[:eff_text_limit]
        item_len = len(item)

        exceeds_count = len(cur_batch) >= max(1, batch_size)
        exceeds_chars = max_batch_chars > 0 and cur_batch and (cur_chars + item_len > max_batch_chars)
        if exceeds_count or exceeds_chars:
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0

        cur_batch.append(item)
        cur_chars += item_len

    if cur_batch:
        batches.append(cur_batch)
    return batches


def count_batches(
    texts: list[str],
    batch_size: int = 64,
    max_batch_chars: int = 8000,
    max_text_chars: int = 4000,
) -> int:
    return len(build_embed_batches(texts, batch_size, max_batch_chars, max_text_chars))


def _is_embed_limit_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    if status == 400 or "error code: 400" in msg:
        keywords = (
            "character",
            "token",
            "length",
            "limit",
            "too long",
            "context",
            "maximum",
            "at most",
            "withinlimit",
        )
        return any(k in msg for k in keywords)
    return False


def _parse_char_limit_from_error(exc: Exception) -> Optional[int]:
    m = re.search(r"at most\s+(\d+)", str(exc), flags=re.IGNORECASE)
    if m:
        val = int(m.group(1))
        if val > 0:
            return val
    return None


async def embed_texts_batch(
    client: AsyncOpenAI,
    texts: list[str],
    model: str,
    batch_size: int = 64,
    concurrency: int = 4,
    max_batch_chars: int = 8000,
    max_text_chars: int = 4000,
    on_batch_done: Optional[Callable[[], None]] = None,
    on_retry: Optional[Callable[[str], None]] = None,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    batches = build_embed_batches(
        texts,
        batch_size=batch_size,
        max_batch_chars=max_batch_chars,
        max_text_chars=max_text_chars,
    )
    sem = asyncio.Semaphore(concurrency)
    results: list[Optional[list[list[float]]]] = [None] * len(batches)

    async def _embed_subbatch(subbatch: list[str], label: str) -> list[list[float]]:
        current = subbatch
        transient_attempts = 0
        trunc_attempts = 0
        while True:
            try:
                async with sem:
                    resp = await client.embeddings.create(model=model, input=current)
                ordered = sorted(resp.data, key=lambda d: d.index)
                return [d.embedding for d in ordered]
            except Exception as exc:
                if _is_embed_limit_error(exc):
                    if len(current) > 1:
                        mid = len(current) // 2
                        split_msg = (
                            f"[Embed {label}] 입력 한도 초과로 배치 자동 분할 "
                            f"({len(current)}건 -> {mid}+{len(current) - mid}건)"
                        )
                        print(split_msg, file=sys.stderr)
                        if on_retry is not None:
                            on_retry(split_msg)
                        left = await _embed_subbatch(current[:mid], f"{label}a")
                        right = await _embed_subbatch(current[mid:], f"{label}b")
                        return left + right
                    if len(current[0]) > 256 and trunc_attempts < 8:
                        trunc_attempts += 1
                        hint_limit = _parse_char_limit_from_error(exc)
                        shrunk = int(len(current[0]) * 0.65)
                        if hint_limit is not None:
                            shrunk = min(shrunk, int(hint_limit * 0.85))
                        new_len = max(256, shrunk)
                        if new_len >= len(current[0]):
                            new_len = max(256, len(current[0]) - 256)
                        trunc_msg = (
                            f"[Embed {label}] 단일 텍스트 길이 초과로 자동 절단 "
                            f"({len(current[0])} -> {new_len}자)"
                        )
                        print(trunc_msg, file=sys.stderr)
                        if on_retry is not None:
                            on_retry(trunc_msg)
                        current = [current[0][:new_len]]
                        continue

                transient_attempts += 1
                if transient_attempts >= 4:
                    raise RuntimeError(f"임베딩 배치 {label} 실패: {exc}") from exc
                wait = min(2 ** transient_attempts, 16)
                err_msg = f"[Embed {label}] 실패 ({transient_attempts}/4): {exc} ({wait}s 후 재시도)"
                print(err_msg, file=sys.stderr)
                if on_retry is not None:
                    on_retry(err_msg)
                await asyncio.sleep(wait)

    async def _worker(idx: int, batch: list[str]) -> None:
        results[idx] = await _embed_subbatch(batch, f"batch {idx+1}/{len(batches)}")
        if on_batch_done is not None:
            on_batch_done()

    await asyncio.gather(*[_worker(i, b) for i, b in enumerate(batches)])
    flat = [vec for batch_vecs in results if batch_vecs is not None for vec in batch_vecs]
    return l2_normalize(np.asarray(flat, dtype=np.float32))


# =============================================================================
# 3. IBF (역교재빈도) 사전 계산
# =============================================================================

def compute_smoothed_ibf(df_books: int, n_books: int, min_books_for_ibf: int = 3) -> float:
    """
    서로 다른 교재(doc_id) 등장 빈도 기반 역교재빈도 계산.
    교재 수가 너무 적은 로컬 테스트(n_books < min_books_for_ibf)에서는 중립값(1.0) 반환.
    """
    if n_books < min_books_for_ibf:
        return 1.0
    return math.log((n_books + 1.0) / (df_books + 1.0))


def compute_step_ibf_across_books(
    step_vecs: np.ndarray,
    step_doc_ids: list[str],
    sim_threshold: float = 0.86,
    chunk_size: int = 1024,
    min_books_for_ibf: int = 3,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    각 추론 단계 벡터가 서로 다른 몇 종의 교재(doc_id)에서 유사도 >= sim_threshold로
    등장하는지 계산해 (df_books, ibf) 배열을 반환.
    """
    n_steps = len(step_doc_ids)
    unique_books = sorted(set(step_doc_ids))
    n_books = len(unique_books)
    if n_steps == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

    book_to_int = {b: idx for idx, b in enumerate(unique_books)}
    doc_int = np.asarray([book_to_int[b] for b in step_doc_ids], dtype=np.int32)

    df_arr = np.ones(n_steps, dtype=np.int32)
    ibf_arr = np.ones(n_steps, dtype=np.float32)

    if n_books < min_books_for_ibf:
        if on_progress is not None:
            on_progress(n_steps, n_steps)
        return df_arr, ibf_arr

    # 청크 단위 행렬곱으로 메모리 폭증 방지
    for start in range(0, n_steps, chunk_size):
        end = min(start + chunk_size, n_steps)
        sims = step_vecs[start:end] @ step_vecs.T  # (chunk, n_steps)
        hits = sims >= sim_threshold
        for local_i in range(end - start):
            matched_books = np.unique(doc_int[hits[local_i]])
            df_b = max(1, int(len(matched_books)))
            df_arr[start + local_i] = df_b
            ibf_arr[start + local_i] = compute_smoothed_ibf(df_b, n_books, min_books_for_ibf)
        if on_progress is not None:
            on_progress(end, n_steps)

    return df_arr, ibf_arr


def compute_sparse_token_df_books(records: list[dict]) -> dict[str, int]:
    token_books: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        doc_id = rec["doc_id"]
        for tok in extract_sparse_fingerprints(rec):
            token_books[tok].add(doc_id)
    return {tok: len(books) for tok, books in token_books.items()}


# =============================================================================
# 4. 백엔드 추상화: Local (NumPy) & pgvector (PostgreSQL / Supabase)
# =============================================================================

PG_DDL_TEMPLATE = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS ir_items (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL,
    item_key TEXT NOT NULL,
    section TEXT,
    problem_number TEXT,
    domain TEXT,
    question_format TEXT,
    problem_text TEXT,
    solution_text TEXT,
    sparse_fingerprints TEXT[] NOT NULL DEFAULT '{{}}',
    ir_json JSONB NOT NULL,
    l1_vec vector({dim}) NOT NULL,
    l3_vec vector({dim}) NOT NULL,
    UNIQUE (doc_id, item_key)
);

CREATE TABLE IF NOT EXISTS ir_steps (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL,
    item_key TEXT NOT NULL,
    step_id TEXT NOT NULL,
    lemma_title TEXT NOT NULL,
    action TEXT NOT NULL,
    canonical_math TEXT,
    weight_hint TEXT NOT NULL,
    df_books INTEGER NOT NULL DEFAULT 1,
    step_ibf REAL NOT NULL DEFAULT 1.0,
    step_vec vector({dim}) NOT NULL,
    UNIQUE (doc_id, item_key, step_id),
    FOREIGN KEY (doc_id, item_key) REFERENCES ir_items(doc_id, item_key) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ir_corpus_stats (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    n_books INTEGER NOT NULL,
    token_df_books JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ir_items_l1_hnsw
    ON ir_items USING hnsw (l1_vec vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_ir_items_l3_hnsw
    ON ir_items USING hnsw (l3_vec vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_ir_items_fp_gin
    ON ir_items USING gin (sparse_fingerprints);
CREATE INDEX IF NOT EXISTS idx_ir_steps_vec_hnsw
    ON ir_steps USING hnsw (step_vec vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_ir_steps_item
    ON ir_steps (doc_id, item_key);
"""


@dataclass
class CandidateItemData:
    doc_id: str
    item_key: str
    section: Optional[str]
    problem_number: Optional[str]
    problem_text: str
    solution_text: str
    sparse_fingerprints: list[str]
    l1_vec: np.ndarray
    l3_vec: np.ndarray
    steps: list[dict]          # step_id, lemma_title, action, weight_hint, step_ibf
    step_vecs: np.ndarray      # (m, d)


class LocalVectorStore:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.meta_path = index_dir / "index_meta.json"
        self.vec_path = index_dir / "index_vecs.npz"
        self.meta: dict[str, Any] = {}
        self.l1_vecs: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.l3_vecs: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.step_vecs: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._item_uid_to_idx: dict[tuple[str, str], int] = {}
        self._item_uid_to_step_indices: dict[tuple[str, str], list[int]] = defaultdict(list)

    def save(
        self,
        items_meta: list[dict],
        steps_meta: list[dict],
        l1_vecs: np.ndarray,
        l3_vecs: np.ndarray,
        step_vecs: np.ndarray,
        token_df_books: dict[str, int],
        embed_model: str,
    ) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        n_books = len({it["doc_id"] for it in items_meta})
        meta = {
            "embed_model": embed_model,
            "n_books": n_books,
            "token_df_books": token_df_books,
            "items": items_meta,
            "steps": steps_meta,
        }
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(
            self.vec_path,
            l1_vecs=l1_vecs,
            l3_vecs=l3_vecs,
            step_vecs=step_vecs,
        )

    def load(self) -> None:
        if not self.meta_path.exists() or not self.vec_path.exists():
            raise FileNotFoundError(f"로컬 인덱스가 없습니다: {self.index_dir}")
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        npz = np.load(self.vec_path)
        self.l1_vecs = npz["l1_vecs"].astype(np.float32)
        self.l3_vecs = npz["l3_vecs"].astype(np.float32)
        self.step_vecs = npz["step_vecs"].astype(np.float32)
        self._item_uid_to_idx = {
            (it["doc_id"], it["item_key"]): i for i, it in enumerate(self.meta["items"])
        }
        self._item_uid_to_step_indices.clear()
        for s_idx, st in enumerate(self.meta["steps"]):
            self._item_uid_to_step_indices[(st["doc_id"], st["item_key"])].append(s_idx)

    @property
    def n_books(self) -> int:
        return int(self.meta.get("n_books", 0))

    @property
    def token_df_books(self) -> dict[str, int]:
        return self.meta.get("token_df_books", {})

    def retrieve_candidates(
        self,
        q_l1_vec: np.ndarray,
        q_l3_vec: np.ndarray,
        q_step_vecs: np.ndarray,
        top_k: int = 30,
    ) -> list[CandidateItemData]:
        candidate_uids: set[tuple[str, str]] = set()
        items = self.meta["items"]
        steps = self.meta["steps"]

        if len(items) > 0:
            s_l1 = self.l1_vecs @ q_l1_vec
            s_l3 = self.l3_vecs @ q_l3_vec
            s_comb = 0.55 * s_l1 + 0.45 * s_l3
            for arr in (s_l1, s_l3, s_comb):
                k = min(top_k, len(arr))
                top_idx = np.argpartition(arr, -k)[-k:]
                for i in top_idx:
                    candidate_uids.add((items[i]["doc_id"], items[i]["item_key"]))

        if len(steps) > 0 and len(q_step_vecs) > 0:
            sim_mat = q_step_vecs @ self.step_vecs.T  # (q_steps, db_steps)
            k_step = min(max(12, top_k // 2), len(steps))
            for r in range(sim_mat.shape[0]):
                top_s = np.argpartition(sim_mat[r], -k_step)[-k_step:]
                for si in top_s:
                    candidate_uids.add((steps[si]["doc_id"], steps[si]["item_key"]))

        return [self.get_item(uid) for uid in candidate_uids]

    def retrieve_for_residual_steps(
        self,
        residual_step_vecs: np.ndarray,
        exclude_uids: set[tuple[str, str]],
        top_k: int = 20,
    ) -> list[CandidateItemData]:
        steps = self.meta["steps"]
        if len(steps) == 0 or len(residual_step_vecs) == 0:
            return []
        sim_mat = residual_step_vecs @ self.step_vecs.T
        k_step = min(top_k, len(steps))
        uids: set[tuple[str, str]] = set()
        for r in range(sim_mat.shape[0]):
            top_s = np.argpartition(sim_mat[r], -k_step)[-k_step:]
            for si in top_s:
                uid = (steps[si]["doc_id"], steps[si]["item_key"])
                if uid not in exclude_uids:
                    uids.add(uid)
        return [self.get_item(uid) for uid in uids]

    def get_item(self, uid: tuple[str, str]) -> CandidateItemData:
        idx = self._item_uid_to_idx[uid]
        it = self.meta["items"][idx]
        s_indices = self._item_uid_to_step_indices.get(uid, [])
        step_list = [self.meta["steps"][si] for si in s_indices]
        step_mat = (
            self.step_vecs[s_indices]
            if s_indices
            else np.zeros((0, self.l1_vecs.shape[1]), dtype=np.float32)
        )
        return CandidateItemData(
            doc_id=it["doc_id"],
            item_key=it["item_key"],
            section=it.get("section"),
            problem_number=it.get("problem_number"),
            problem_text=it.get("problem_text", ""),
            solution_text=it.get("solution_text", ""),
            sparse_fingerprints=it.get("sparse_fingerprints", []),
            l1_vec=self.l1_vecs[idx],
            l3_vec=self.l3_vecs[idx],
            steps=step_list,
            step_vecs=step_mat,
        )


class PgVectorStore:
    """psycopg3 + pgvector 기반 PostgreSQL/Supabase 백엔드."""

    def __init__(self, dsn: str):
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise ImportError(
                'pgvector 백엔드를 쓰려면 `pip install "psycopg[binary]" pgvector`가 필요합니다.'
            ) from exc

        self._psycopg = psycopg
        self._register_vector = register_vector
        self.dsn = dsn
        self.conn = psycopg.connect(dsn)
        self._register_vector(self.conn)
        self._n_books = 0
        self._token_df_books: dict[str, int] = {}

    def close(self) -> None:
        self.conn.close()

    def init_schema(self, embed_dim: int) -> None:
        ddl = PG_DDL_TEMPLATE.format(dim=embed_dim)
        with self.conn.cursor() as cur:
            cur.execute(ddl)
        self.conn.commit()

    def upsert_corpus(
        self,
        items_meta: list[dict],
        steps_meta: list[dict],
        l1_vecs: np.ndarray,
        l3_vecs: np.ndarray,
        step_vecs: np.ndarray,
        token_df_books: dict[str, int],
    ) -> None:
        with self.conn.cursor() as cur:
            for i, it in enumerate(items_meta):
                cur.execute(
                    """
                    INSERT INTO ir_items (
                        doc_id, item_key, section, problem_number, domain, question_format,
                        problem_text, solution_text, sparse_fingerprints, ir_json, l1_vec, l3_vec
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (doc_id, item_key) DO UPDATE SET
                        section = EXCLUDED.section,
                        problem_number = EXCLUDED.problem_number,
                        domain = EXCLUDED.domain,
                        question_format = EXCLUDED.question_format,
                        problem_text = EXCLUDED.problem_text,
                        solution_text = EXCLUDED.solution_text,
                        sparse_fingerprints = EXCLUDED.sparse_fingerprints,
                        ir_json = EXCLUDED.ir_json,
                        l1_vec = EXCLUDED.l1_vec,
                        l3_vec = EXCLUDED.l3_vec
                    """,
                    (
                        it["doc_id"],
                        it["item_key"],
                        it.get("section"),
                        it.get("problem_number"),
                        it.get("domain"),
                        it.get("question_format"),
                        it.get("problem_text", ""),
                        it.get("solution_text", ""),
                        it.get("sparse_fingerprints", []),
                        json.dumps(it["ir"], ensure_ascii=False),
                        l1_vecs[i],
                        l3_vecs[i],
                    ),
                )

            for i, st in enumerate(steps_meta):
                cur.execute(
                    """
                    INSERT INTO ir_steps (
                        doc_id, item_key, step_id, lemma_title, action, canonical_math,
                        weight_hint, df_books, step_ibf, step_vec
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (doc_id, item_key, step_id) DO UPDATE SET
                        lemma_title = EXCLUDED.lemma_title,
                        action = EXCLUDED.action,
                        canonical_math = EXCLUDED.canonical_math,
                        weight_hint = EXCLUDED.weight_hint,
                        df_books = EXCLUDED.df_books,
                        step_ibf = EXCLUDED.step_ibf,
                        step_vec = EXCLUDED.step_vec
                    """,
                    (
                        st["doc_id"],
                        st["item_key"],
                        st["step_id"],
                        st["lemma_title"],
                        st["action"],
                        st.get("canonical_math"),
                        st["weight_hint"],
                        int(st["df_books"]),
                        float(st["step_ibf"]),
                        step_vecs[i],
                    ),
                )

            n_books = len({it["doc_id"] for it in items_meta})
            cur.execute(
                """
                INSERT INTO ir_corpus_stats (id, n_books, token_df_books, updated_at)
                VALUES (1, %s, %s::jsonb, NOW())
                ON CONFLICT (id) DO UPDATE SET
                    n_books = EXCLUDED.n_books,
                    token_df_books = EXCLUDED.token_df_books,
                    updated_at = NOW()
                """,
                (n_books, json.dumps(token_df_books, ensure_ascii=False)),
            )
        self.conn.commit()

    def load_stats(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("SELECT n_books, token_df_books FROM ir_corpus_stats WHERE id = 1")
            row = cur.fetchone()
            if row:
                self._n_books = int(row[0])
                self._token_df_books = dict(row[1])
            else:
                cur.execute("SELECT COUNT(DISTINCT doc_id) FROM ir_items")
                self._n_books = int(cur.fetchone()[0])
                self._token_df_books = {}

    @property
    def n_books(self) -> int:
        return self._n_books

    @property
    def token_df_books(self) -> dict[str, int]:
        return self._token_df_books

    def _fetch_items_by_uids(self, uids: list[tuple[str, str]]) -> list[CandidateItemData]:
        if not uids:
            return []
        results: list[CandidateItemData] = []
        with self.conn.cursor() as cur:
            for doc_id, item_key in uids:
                cur.execute(
                    """
                    SELECT doc_id, item_key, section, problem_number, problem_text,
                           solution_text, sparse_fingerprints, l1_vec, l3_vec
                    FROM ir_items WHERE doc_id = %s AND item_key = %s
                    """,
                    (doc_id, item_key),
                )
                row = cur.fetchone()
                if not row:
                    continue
                cur.execute(
                    """
                    SELECT step_id, lemma_title, action, canonical_math, weight_hint, df_books, step_ibf, step_vec
                    FROM ir_steps WHERE doc_id = %s AND item_key = %s ORDER BY step_id
                    """,
                    (doc_id, item_key),
                )
                s_rows = cur.fetchall()
                steps = [
                    {
                        "doc_id": doc_id,
                        "item_key": item_key,
                        "step_id": r[0],
                        "lemma_title": r[1],
                        "action": r[2],
                        "canonical_math": r[3],
                        "weight_hint": r[4],
                        "df_books": r[5],
                        "step_ibf": float(r[6]),
                    }
                    for r in s_rows
                ]
                l1_v = np.asarray(row[7], dtype=np.float32)
                l3_v = np.asarray(row[8], dtype=np.float32)
                s_vecs = (
                    np.stack([np.asarray(r[7], dtype=np.float32) for r in s_rows], axis=0)
                    if s_rows
                    else np.zeros((0, l1_v.shape[0]), dtype=np.float32)
                )
                results.append(
                    CandidateItemData(
                        doc_id=row[0],
                        item_key=row[1],
                        section=row[2],
                        problem_number=row[3],
                        problem_text=row[4] or "",
                        solution_text=row[5] or "",
                        sparse_fingerprints=list(row[6] or []),
                        l1_vec=l1_v,
                        l3_vec=l3_v,
                        steps=steps,
                        step_vecs=s_vecs,
                    )
                )
        return results

    def retrieve_candidates(
        self,
        q_l1_vec: np.ndarray,
        q_l3_vec: np.ndarray,
        q_step_vecs: np.ndarray,
        top_k: int = 30,
    ) -> list[CandidateItemData]:
        uids: set[tuple[str, str]] = set()
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT doc_id, item_key FROM ir_items ORDER BY l1_vec <=> %s LIMIT %s",
                (q_l1_vec, top_k),
            )
            uids.update(cur.fetchall())

            cur.execute(
                "SELECT doc_id, item_key FROM ir_items ORDER BY l3_vec <=> %s LIMIT %s",
                (q_l3_vec, top_k),
            )
            uids.update(cur.fetchall())

            k_step = max(10, top_k // 2)
            for sv in q_step_vecs:
                cur.execute(
                    "SELECT doc_id, item_key FROM ir_steps ORDER BY step_vec <=> %s LIMIT %s",
                    (sv, k_step),
                )
                uids.update(cur.fetchall())

        return self._fetch_items_by_uids(list(uids))

    def retrieve_for_residual_steps(
        self,
        residual_step_vecs: np.ndarray,
        exclude_uids: set[tuple[str, str]],
        top_k: int = 20,
    ) -> list[CandidateItemData]:
        uids: set[tuple[str, str]] = set()
        with self.conn.cursor() as cur:
            for sv in residual_step_vecs:
                cur.execute(
                    "SELECT doc_id, item_key FROM ir_steps ORDER BY step_vec <=> %s LIMIT %s",
                    (sv, top_k),
                )
                for uid in cur.fetchall():
                    if uid not in exclude_uids:
                        uids.add(uid)
        return self._fetch_items_by_uids(list(uids))


# =============================================================================
# 5. 핵심 스코어링 엔진: 잔여 단계 검색 + IBF 보편 유형 필터 + 베이즈 재정렬
# =============================================================================

@dataclass
class ScorerConfig:
    residual_tau: float = 0.72         # 이 유사도 미만인 단계를 잔여 단계(Q_res)로 간주
    combo_lambda: float = 0.08         # 출처 추가 1개당 페널티 λ
    combo_min_gain: float = 0.05       # 단일 출처 대비 최소 상승폭
    max_combo_sources: int = 3         # 조합 출처 상한 (2~3개)
    universal_ibf_thresh: float = 0.35 # 평균 IBF가 이 값 미만이고 마진도 작으면 보편 유형
    universal_margin_thresh: float = 0.04
    unknown_score_thresh: float = 0.56 # 이 미만이면 DB 외/자체 출제
    bayes_alpha: float = 0.45          # 시험지 사전확률 보정 지수 α
    min_books_for_ibf: int = 3         # IBF 보편유형 필터가 작동하는 최소 코퍼스 교재 수


def sparse_fingerprint_similarity(
    q_tokens: list[str],
    c_tokens: list[str],
    token_df_books: dict[str, int],
    n_books: int,
    min_books_for_ibf: int,
) -> tuple[float, float]:
    """IBF 가중 Jaccard 유사도와 매칭 지문 평균 IBF 반환."""
    q_set, c_set = set(q_tokens), set(c_tokens)
    if not q_set or not c_set:
        return 0.0, 1.0
    union = q_set | c_set
    inter = q_set & c_set
    if not inter:
        return 0.0, 1.0

    def _w(tok: str) -> float:
        df = token_df_books.get(tok, 1)
        base = compute_smoothed_ibf(df, n_books, min_books_for_ibf)
        # 수식/위상 지문은 일반 concept_tag보다 가중치 우대
        boost = 1.6 if not tok.startswith("tag:") else 0.7
        return max(0.05, base) * boost

    num = sum(_w(t) for t in inter)
    den = sum(_w(t) for t in union)
    avg_ibf = float(np.mean([compute_smoothed_ibf(token_df_books.get(t, 1), n_books, min_books_for_ibf) for t in inter]))
    return (num / den if den > 0 else 0.0), avg_ibf


def score_single_candidate(
    q_l1_vec: np.ndarray,
    q_l3_vec: np.ndarray,
    q_tokens: list[str],
    q_steps: list[dict],
    q_step_vecs: np.ndarray,
    cand: CandidateItemData,
    token_df_books: dict[str, int],
    n_books: int,
    cfg: ScorerConfig,
) -> tuple[SourceCandidate, list[StepMatchDetail]]:
    # Layer 1 + Layer 3 표면·지문 점수
    l1_sim = float(np.dot(q_l1_vec, cand.l1_vec))
    l3_dense = float(np.dot(q_l3_vec, cand.l3_vec))
    l3_sparse, fp_ibf = sparse_fingerprint_similarity(
        q_tokens, cand.sparse_fingerprints, token_df_books, n_books, cfg.min_books_for_ibf
    )
    surface_score = 0.45 * max(0.0, l1_sim) + 0.35 * max(0.0, l3_dense) + 0.20 * l3_sparse

    # Layer 2 추론 단계 Max-Sim (단계 중요도 * 희소성 가중)
    alignments: list[StepMatchDetail] = []
    weights: list[float] = []
    weighted_sims: list[float] = []
    matched_ibfs: list[float] = []
    covered_core = 0

    if len(q_steps) > 0 and len(cand.steps) > 0:
        sim_mat = q_step_vecs @ cand.step_vecs.T  # (q_steps, c_steps)
        for qi, qst in enumerate(q_steps):
            best_j = int(np.argmax(sim_mat[qi]))
            best_sim = float(max(0.0, sim_mat[qi, best_j]))
            cst = cand.steps[best_j]
            s_ibf = float(cst.get("step_ibf", 1.0))
            base_w = STEP_WEIGHT_MAP.get(qst.get("weight_hint", "supporting"), 0.5)
            # IBF가 0에 가까운 보편 단계는 가중치를 낮춰 과대평가 방지
            eff_w = base_w * (0.25 + 0.75 * min(s_ibf, 2.5) / 2.5)

            weights.append(eff_w)
            weighted_sims.append(eff_w * best_sim)
            if best_sim >= cfg.residual_tau:
                matched_ibfs.append(s_ibf)
                if qst.get("weight_hint") == "core":
                    covered_core += 1

            alignments.append(
                StepMatchDetail(
                    query_step_id=qst["step_id"],
                    query_lemma=qst["lemma_title"],
                    weight_hint=qst.get("weight_hint", "supporting"),
                    matched_doc_id=cand.doc_id,
                    matched_item_key=cand.item_key,
                    matched_step_id=cst["step_id"],
                    matched_lemma=cst["lemma_title"],
                    similarity=round(best_sim, 4),
                    step_ibf=round(s_ibf, 4),
                )
            )
        logic_score = sum(weighted_sims) / max(1e-6, sum(weights))
    else:
        logic_score = surface_score

    # 평균 IBF: 매칭된 단계 IBF와 지문 IBF 결합
    avg_ibf = (
        0.65 * float(np.mean(matched_ibfs)) + 0.35 * fp_ibf
        if matched_ibfs
        else fp_ibf
    )

    # 표면 계승도와 논리 보존도 결합 (논리 비중 우대, 단 초고희소 지문일 때 표면 점수 보강)
    fp_bonus = 0.08 if (l3_sparse >= 0.45 and fp_ibf >= 1.2) else 0.0
    raw_combined = min(1.0, 0.42 * surface_score + 0.58 * logic_score + fp_bonus)

    sc = SourceCandidate(
        doc_id=cand.doc_id,
        item_key=cand.item_key,
        section=cand.section,
        problem_number=cand.problem_number,
        surface_score=round(surface_score, 4),
        logic_score=round(logic_score, 4),
        raw_combined_score=round(raw_combined, 4),
        final_score=round(raw_combined, 4),
        avg_ibf=round(avg_ibf, 4),
        covered_core_steps=covered_core,
    )
    return sc, alignments


def evaluate_combo_alignment(
    q_steps: list[dict],
    q_step_vecs: np.ndarray,
    selected_cands: list[CandidateItemData],
    cfg: ScorerConfig,
) -> tuple[float, float, list[StepMatchDetail], list[int]]:
    """
    다중 출처 집합 S에 대해 가중 집합 커버(Weighted Set Cover) 점수 계산:
    Score(Q, S) = (Σ w_i * max_{s in S} sim(q_i, s)) / Σ w_i - λ(|S| - 1)
    반환: (penalized_logic_score, raw_logic_score, alignments, per_source_exclusive_counts)
    """
    if not q_steps or not selected_cands:
        return 0.0, 0.0, [], [0] * len(selected_cands)

    weights: list[float] = []
    weighted_sims: list[float] = []
    alignments: list[StepMatchDetail] = []
    source_wins = [0] * len(selected_cands)

    for qi, qst in enumerate(q_steps):
        best_sim = -1.0
        best_src_idx = -1
        best_step: Optional[dict] = None

        for si, cand in enumerate(selected_cands):
            if len(cand.steps) == 0:
                continue
            sims = cand.step_vecs @ q_step_vecs[qi]
            j = int(np.argmax(sims))
            sim_val = float(max(0.0, sims[j]))
            if sim_val > best_sim:
                best_sim = sim_val
                best_src_idx = si
                best_step = cand.steps[j]

        if best_step is None:
            continue
        s_ibf = float(best_step.get("step_ibf", 1.0))
        base_w = STEP_WEIGHT_MAP.get(qst.get("weight_hint", "supporting"), 0.5)
        eff_w = base_w * (0.25 + 0.75 * min(s_ibf, 2.5) / 2.5)
        weights.append(eff_w)
        weighted_sims.append(eff_w * best_sim)

        if best_sim >= cfg.residual_tau and qst.get("weight_hint") in ("core", "supporting"):
            source_wins[best_src_idx] += 1

        src_cand = selected_cands[best_src_idx]
        alignments.append(
            StepMatchDetail(
                query_step_id=qst["step_id"],
                query_lemma=qst["lemma_title"],
                weight_hint=qst.get("weight_hint", "supporting"),
                matched_doc_id=src_cand.doc_id,
                matched_item_key=src_cand.item_key,
                matched_step_id=best_step["step_id"],
                matched_lemma=best_step["lemma_title"],
                similarity=round(best_sim, 4),
                step_ibf=round(s_ibf, 4),
            )
        )

    raw_logic = sum(weighted_sims) / max(1e-6, sum(weights))
    penalized = raw_logic - cfg.combo_lambda * (len(selected_cands) - 1)
    return penalized, raw_logic, alignments, source_wins


def run_residual_combo_search(
    store: LocalVectorStore | PgVectorStore,
    q_steps: list[dict],
    q_step_vecs: np.ndarray,
    primary_cand: CandidateItemData,
    primary_sc: SourceCandidate,
    primary_alignments: list[StepMatchDetail],
    cand_pool: dict[tuple[str, str], CandidateItemData],
    cand_scores: dict[tuple[str, str], SourceCandidate],
    cfg: ScorerConfig,
) -> tuple[list[SourceCandidate], list[StepMatchDetail], float, float]:
    """
    1차 후보 S1으로 커버되지 않은 잔여 단계 Q_res에 대해 2~3차 조합 후보를 탐욕적으로 탐색.
    반환: (selected_sources, best_alignments, combo_gain, combo_logic_score)
    """
    selected_cands = [primary_cand]
    selected_scs = [primary_sc]
    best_penalized, best_raw_logic, best_aligns, _ = evaluate_combo_alignment(
        q_steps, q_step_vecs, selected_cands, cfg
    )
    baseline_penalized = best_penalized

    for _ in range(cfg.max_combo_sources - 1):
        # 현재 선택 집합이 커버하지 못한 core/supporting 잔여 단계 추출
        res_indices = [
            i
            for i, al in enumerate(best_aligns)
            if al.similarity < cfg.residual_tau and al.weight_hint in ("core", "supporting")
        ]
        if not res_indices:
            break

        exclude_uids = {(c.doc_id, c.item_key) for c in selected_cands}
        res_vecs = q_step_vecs[res_indices]
        extra_cands = store.retrieve_for_residual_steps(res_vecs, exclude_uids=exclude_uids, top_k=15)
        for ec in extra_cands:
            cand_pool.setdefault((ec.doc_id, ec.item_key), ec)

        best_next_cand: Optional[CandidateItemData] = None
        best_next_tuple = None

        for uid, cand in cand_pool.items():
            if uid in exclude_uids:
                continue
            trial = selected_cands + [cand]
            pen, raw_l, aligns, wins = evaluate_combo_alignment(q_steps, q_step_vecs, trial, cfg)
            # 새로 추가되는 출처가 최소 1개 이상의 비중복 core/supporting 단계를 담당해야 인정
            if wins[-1] < 1:
                continue
            if pen > best_penalized + 1e-4:
                best_penalized = pen
                best_next_cand = cand
                best_next_tuple = (pen, raw_l, aligns)

        if best_next_cand is None or best_next_tuple is None:
            break

        selected_cands.append(best_next_cand)
        uid = (best_next_cand.doc_id, best_next_cand.item_key)
        if uid in cand_scores:
            selected_scs.append(cand_scores[uid])
        else:
            # 풀 밖에서 잔여 검색으로 새로 유입된 2차 후보의 요약 메타 생성
            selected_scs.append(
                SourceCandidate(
                    doc_id=best_next_cand.doc_id,
                    item_key=best_next_cand.item_key,
                    section=best_next_cand.section,
                    problem_number=best_next_cand.problem_number,
                    surface_score=0.0,
                    logic_score=round(best_next_tuple[1], 4),
                    raw_combined_score=round(best_next_tuple[0], 4),
                    final_score=round(best_next_tuple[0], 4),
                    avg_ibf=round(
                        float(np.mean([st.get("step_ibf", 1.0) for st in best_next_cand.steps]))
                        if best_next_cand.steps else 1.0,
                        4,
                    ),
                )
            )
        _, best_raw_logic, best_aligns = best_next_tuple

    combo_gain = max(0.0, best_penalized - baseline_penalized)
    if len(selected_scs) > 1 and combo_gain >= cfg.combo_min_gain:
        return selected_scs, best_aligns, round(combo_gain, 4), round(best_raw_logic, 4)

    return [primary_sc], primary_alignments, 0.0, primary_sc.logic_score


def compute_cross_book_margin(ranked_candidates: list[SourceCandidate]) -> tuple[float, list[SourceCandidate]]:
    """1위 교재(Book A) 최고점과 타 교재(Book B != A) 최고점 간 마진 산출."""
    if not ranked_candidates:
        return 0.0, []
    top_book = ranked_candidates[0].doc_id
    other_books: list[SourceCandidate] = []
    seen_books: set[str] = {top_book}
    for sc in ranked_candidates[1:]:
        if sc.doc_id not in seen_books:
            other_books.append(sc)
            seen_books.add(sc.doc_id)
        if len(other_books) >= 3:
            break
    if not other_books:
        return 1.0, []
    margin = max(0.0, ranked_candidates[0].final_score - other_books[0].final_score)
    return round(margin, 4), other_books


def classify_verdict(
    top_sc: Optional[SourceCandidate],
    is_combo: bool,
    combo_score: float,
    avg_ibf: float,
    margin: float,
    n_books: int,
    cfg: ScorerConfig,
) -> VerdictType:
    if top_sc is None:
        return "ORIGINAL_OR_UNKNOWN"

    eff_score = combo_score if is_combo else top_sc.final_score
    if eff_score < cfg.unknown_score_thresh:
        return "ORIGINAL_OR_UNKNOWN"

    # 충분한 교재 코퍼스가 있을 때만 보편 유형 필터 가동
    if (
        not is_combo
        and n_books >= cfg.min_books_for_ibf
        and avg_ibf < cfg.universal_ibf_thresh
        and margin < cfg.universal_margin_thresh
    ):
        return "UNIVERSAL_TYPE"

    if is_combo:
        return "MULTI_SOURCE_COMBO"
    return "SINGLE_SOURCE"


# =============================================================================
# 6. 선택적 LLM 변형 연산자 Diff 생성기
# =============================================================================

DIFF_SYSTEM_PROMPT = """당신은 한국 고교 수학 기출 변형 분석기입니다.
원본 부교재 문항(단일 또는 복수)과 학교 기출 문항을 비교해 어떤 변형 연산자가 적용되었는지 JSON으로 진단하세요.

operators 후보 예시:
- 수치_계수_변형
- 입출력_치환_역발상
- 표현양식_전환
- 문항형식_변환
- 조건_강화_케이스추가
- 다중출처_단계결합
- 동형수식_표기치환

반드시 아래 JSON 스키마로만 응답하세요:
{"operators": [...], "surface_changes": "...", "logic_changes": "...", "summary": "..."}"""


async def generate_transformation_diff(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    model: str,
    query_rec: dict,
    source_cands: list[CandidateItemData],
    use_json_object: bool = True,
) -> Optional[TransformationDiff]:
    src_blocks = []
    for idx, sc in enumerate(source_cands, 1):
        src_blocks.append(
            f"[원본 후보 {idx}: {sc.doc_id} / {sc.item_key}]\n"
            f"문제: {sc.problem_text}\n해설 요약: {sc.solution_text[:800]}"
        )
    user_msg = (
        "\n\n".join(src_blocks)
        + f"\n\n[입력 학교 기출: {query_rec['doc_id']} / {query_rec['item_key']}]\n"
        + f"문제: {query_rec.get('problem_text', '')}\n"
        + f"해설 요약: {query_rec.get('solution_text', '')[:800]}"
    )

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": DIFF_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}

    async with sem:
        try:
            resp = await client.chat.completions.create(**kwargs)
            raw = resp.choices[0].message.content or "{}"
            return TransformationDiff.model_validate(parse_json_resilient(raw))
        except Exception as exc:
            print(f"[Diff {query_rec['item_key']}] 생성 실패: {exc}", file=sys.stderr)
            return None


# =============================================================================
# 7. Web UI & .env 공통 설정 헬퍼
# =============================================================================

def _resolve_web_options(args: argparse.Namespace) -> tuple[bool, str, int, bool, bool]:
    web_enabled = (not args.no_web) and env_bool("WEB_UI", default=True)
    web_host = args.web_host or env_str("WEB_HOST", default="127.0.0.1") or "127.0.0.1"
    web_port = args.web_port if args.web_port is not None else env_int("WEB_PORT", default=8765)
    keep_web = args.keep_web or env_bool("KEEP_WEB", default=False)
    open_browser = args.open_browser or env_bool("OPEN_BROWSER", default=False)
    return web_enabled, web_host, web_port, keep_web, open_browser


async def _shutdown_web_server(web_server: Any, web_url: Optional[str], keep_web: bool) -> None:
    if web_server is None:
        return
    if keep_web:
        print(f"[Web UI] --keep-web 유지 중 ({web_url}). 종료하려면 Ctrl+C를 누르세요.")
        try:
            while True:
                await asyncio.sleep(1.0)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
    else:
        await asyncio.sleep(1.0)
    web_server.stop()


# =============================================================================
# 8. CLI 명령 실행부: init-pg / index / match
# =============================================================================

async def cmd_index(args: argparse.Namespace) -> None:
    loaded_env = load_env_file(args.env_file, script_dir=Path(__file__).resolve().parent)
    if loaded_env:
        print(f"[Env] 로드됨: {loaded_env}")

    index_dir = Path(args.index_dir or env_str("INDEX_DIR", default="./local_index") or "./local_index").resolve()
    embed_model = args.embed_model or env_str("EMBED_MODEL", default="text-embedding-3-small") or "text-embedding-3-small"
    batch_size = args.batch_size if args.batch_size is not None else env_int("EMBED_BATCH_SIZE", "BATCH_SIZE", default=64)
    max_batch_chars = (
        args.max_batch_chars
        if args.max_batch_chars is not None
        else env_int("EMBED_MAX_BATCH_CHARS", default=8000)
    )
    max_text_chars = (
        args.max_text_chars
        if args.max_text_chars is not None
        else env_int("EMBED_MAX_TEXT_CHARS", default=4000)
    )
    concurrency = args.concurrency if args.concurrency is not None else env_int("CONCURRENCY", default=4)

    api_key = args.api_key or env_str("EMBED_API_KEY", "OPENAI_API_KEY")
    base_url = args.base_url or env_str("EMBED_BASE_URL", "OPENAI_BASE_URL")
    if not api_key:
        raise ValueError("API 키가 필요합니다 (--api-key 또는 .env/환경변수 EMBED_API_KEY, OPENAI_API_KEY).")

    dsn = args.dsn or env_str("DATABASE_URL")
    if args.backend == "pgvector" and not dsn:
        raise ValueError("pgvector 백엔드에는 --dsn 또는 DATABASE_URL이 필요합니다.")

    web_enabled, web_host, web_port, keep_web, open_browser = _resolve_web_options(args)
    monitor: Optional[MatcherMonitor] = None
    web_server = None
    web_url: Optional[str] = None
    output_target = str(index_dir) if args.backend == "local" else "pgvector (DATABASE_URL)"

    if web_enabled:
        monitor = MatcherMonitor(mode="index")
        monitor.set_config(
            config={
                "backend": args.backend,
                "embed_model": embed_model,
                "batch_size": batch_size,
                "concurrency": concurrency,
            },
            output_path=output_target,
        )
        web_server = create_matcher_web_server(monitor, host=web_host, port=web_port)
        web_url = web_server.start(open_browser=open_browser)
        print(f"[Web UI] 실시간 인덱싱 대시보드: {web_url}")
        if loaded_env:
            monitor.log(f".env 로드됨: {loaded_env}", phase="system")

    try:
        # Phase 1: Load *.ir3.jsonl
        if monitor is not None:
            monitor.start_phase("load", total=len(args.inputs), message="입력 파일 탐색 중...")

        input_files: list[Path] = []
        seen_paths: set[Path] = set()
        for pattern in args.inputs:
            direct = Path(pattern)
            if direct.is_file():
                rp = direct.resolve()
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    input_files.append(rp)
            else:
                for m in sorted(glob.glob(pattern)):
                    rp = Path(m).resolve()
                    if rp.is_file() and rp not in seen_paths:
                        seen_paths.add(rp)
                        input_files.append(rp)

        if not input_files:
            raise FileNotFoundError("인덱싱할 *.ir3.jsonl 파일을 찾을 수 없습니다.")

        if monitor is not None:
            monitor.update_phase("load", total=len(input_files), message=f"{len(input_files)}개 파일 로드 중...")

        records: list[dict] = []
        for idx, fp in enumerate(input_files, start=1):
            rows = load_jsonl(fp)
            records.extend(rows)
            doc_ids = sorted({r["doc_id"] for r in rows})
            msg = f"[Index] 로드: {fp.name} ({len(rows)}문항)"
            print(msg)
            if monitor is not None:
                monitor.add_loaded_file(fp.name, len(rows), doc_ids)
                monitor.update_phase("load", completed=idx, message=f"{fp.name} ({len(rows)}문항)")
                monitor.log(msg, phase="load")

        unique_books = sorted({r["doc_id"] for r in records})
        summary_msg = f"[Index] 총 {len(records)}문항, 서로 다른 교재 {len(unique_books)}종 확인."
        print(summary_msg)
        if monitor is not None:
            monitor.set_corpus_stats({"total_items": len(records), "n_books": len(unique_books)})
            monitor.finish_phase("load", message=f"{len(records)}문항 · 교재 {len(unique_books)}종")
            monitor.log(summary_msg, phase="load")

        if len(unique_books) < args.min_books_for_ibf:
            warn_msg = (
                f"[경고] 교재 수가 {len(unique_books)}종(< {args.min_books_for_ibf})이므로 "
                f"IBF는 중립값(1.0)으로 기록됩니다. 보편 유형 필터를 활성화하려면 3종 이상의 교재를 함께 인덱싱하세요."
            )
            print(warn_msg, file=sys.stderr)
            if monitor is not None:
                monitor.log(warn_msg, level="warn", phase="load")

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)

        # Phase 2: Batch Embeddings
        l1_texts = [build_layer1_text(r) for r in records]
        l3_texts = [build_layer3_text(r) for r in records]

        steps_meta: list[dict] = []
        step_texts: list[str] = []
        for r in records:
            for st in r["ir"]["layer2_dag"].get("steps", []):
                steps_meta.append(
                    {
                        "doc_id": r["doc_id"],
                        "item_key": r["item_key"],
                        "step_id": st["step_id"],
                        "lemma_title": st["lemma_title"],
                        "action": st["action"],
                        "canonical_math": st.get("canonical_math"),
                        "weight_hint": st.get("weight_hint", "supporting"),
                    }
                )
                step_texts.append(build_step_text(st))

        embed_msg = f"[Index] 배치 임베딩 생성 중... (L1={len(l1_texts)}, L3={len(l3_texts)}, Steps={len(step_texts)})"
        print(embed_msg)
        if monitor is not None:
            monitor.set_corpus_stats({"total_steps": len(step_texts)})
            monitor.start_phase("embed", message=embed_msg)
            monitor.init_embed_streams(
                [
                    ("l1", "Layer 1", count_batches(l1_texts, batch_size, max_batch_chars, max_text_chars)),
                    ("l3", "Layer 3", count_batches(l3_texts, batch_size, max_batch_chars, max_text_chars)),
                    ("steps", "Layer 2 Steps", count_batches(step_texts, batch_size, max_batch_chars, max_text_chars)),
                ]
            )
            monitor.log(embed_msg, phase="embed")

        l1_vecs, l3_vecs, step_vecs = await asyncio.gather(
            embed_texts_batch(
                client,
                l1_texts,
                embed_model,
                batch_size,
                concurrency,
                max_batch_chars=max_batch_chars,
                max_text_chars=max_text_chars,
                on_batch_done=(lambda: monitor.advance_embed_stream("l1")) if monitor else None,
                on_retry=(lambda m: monitor.log(m, level="warn", phase="embed")) if monitor else None,
            ),
            embed_texts_batch(
                client,
                l3_texts,
                embed_model,
                batch_size,
                concurrency,
                max_batch_chars=max_batch_chars,
                max_text_chars=max_text_chars,
                on_batch_done=(lambda: monitor.advance_embed_stream("l3")) if monitor else None,
                on_retry=(lambda m: monitor.log(m, level="warn", phase="embed")) if monitor else None,
            ),
            embed_texts_batch(
                client,
                step_texts,
                embed_model,
                batch_size,
                concurrency,
                max_batch_chars=max_batch_chars,
                max_text_chars=max_text_chars,
                on_batch_done=(lambda: monitor.advance_embed_stream("steps")) if monitor else None,
                on_retry=(lambda m: monitor.log(m, level="warn", phase="embed")) if monitor else None,
            ),
        )
        if monitor is not None:
            monitor.finish_phase("embed", message=f"L1 {len(l1_texts)} · L3 {len(l3_texts)} · Steps {len(step_texts)} 완료")

        # Phase 3: IBF Precomputation
        ibf_msg = "[Index] 다중 교재 역교재빈도(IBF) 계산 중..."
        print(ibf_msg)
        if monitor is not None:
            monitor.start_phase("ibf", total=max(1, len(steps_meta)), message=ibf_msg)
            monitor.log(ibf_msg, phase="ibf")

        step_doc_ids = [s["doc_id"] for s in steps_meta]
        df_arr, ibf_arr = await asyncio.to_thread(
            compute_step_ibf_across_books,
            step_vecs,
            step_doc_ids,
            args.ibf_sim_threshold,
            1024,
            args.min_books_for_ibf,
            (lambda done, total: monitor.update_phase("ibf", completed=done, total=total, message=f"{done}/{total} 단계 IBF 계산"))
            if monitor
            else None,
        )
        for i, st in enumerate(steps_meta):
            st["df_books"] = int(df_arr[i])
            st["step_ibf"] = round(float(ibf_arr[i]), 4)

        token_df_books = compute_sparse_token_df_books(records)
        if monitor is not None:
            monitor.set_corpus_stats({"unique_tokens": len(token_df_books)})
            monitor.finish_phase("ibf", message=f"단계 {len(steps_meta)}개 · Sparse 지문 {len(token_df_books)}개 완료")

        items_meta = [
            {
                "doc_id": r["doc_id"],
                "item_key": r["item_key"],
                "section": r.get("section"),
                "problem_number": r.get("problem_number"),
                "domain": r["ir"]["layer1_slots"].get("domain"),
                "question_format": r["ir"]["layer1_slots"].get("question_format"),
                "problem_text": r.get("problem_text", ""),
                "solution_text": r.get("solution_text", ""),
                "sparse_fingerprints": extract_sparse_fingerprints(r),
                "ir": r["ir"],
            }
            for r in records
        ]

        # Phase 4: Store index
        if monitor is not None:
            monitor.start_phase("store", total=1, message=f"{args.backend} 백엔드에 저장 중...")

        if args.backend == "local":
            store = LocalVectorStore(index_dir)
            await asyncio.to_thread(
                store.save, items_meta, steps_meta, l1_vecs, l3_vecs, step_vecs, token_df_books, embed_model
            )
            done_msg = f"[Index] 로컬 인덱스 저장 완료: {index_dir}"
            print(done_msg)
        else:
            assert dsn is not None
            store_pg = PgVectorStore(dsn)
            try:
                await asyncio.to_thread(
                    store_pg.upsert_corpus, items_meta, steps_meta, l1_vecs, l3_vecs, step_vecs, token_df_books
                )
            finally:
                store_pg.close()
            done_msg = "[Index] pgvector DB 적재 완료."
            print(done_msg)

        if monitor is not None:
            monitor.update_phase("store", completed=1)
            monitor.mark_output_saved(output_target)
            monitor.finish_phase("store", message=done_msg)
            monitor.log(done_msg, phase="store")
            monitor.finish_pipeline(success=True)
    except Exception as exc:
        if monitor is not None:
            err_msg = f"{type(exc).__name__}: {exc}"
            monitor.finish_pipeline(success=False, error=err_msg)
            monitor.log(f"인덱싱 실패: {err_msg}", level="error", phase="system")
        raise
    finally:
        await _shutdown_web_server(web_server, web_url, keep_web)


async def cmd_match(args: argparse.Namespace) -> None:
    loaded_env = load_env_file(args.env_file, script_dir=Path(__file__).resolve().parent)
    if loaded_env:
        print(f"[Env] 로드됨: {loaded_env}")

    query_path = Path(args.query_jsonl).resolve()
    query_records = load_jsonl(query_path)
    if not query_records:
        raise ValueError(f"입력 쿼리 JSONL이 비어 있습니다: {query_path}")

    index_dir = Path(args.index_dir or env_str("INDEX_DIR", default="./local_index") or "./local_index").resolve()
    out_path = Path(args.out or env_str("MATCH_OUT", default="./output/match_results.jsonl") or "./output/match_results.jsonl").resolve()
    batch_size = args.batch_size if args.batch_size is not None else env_int("EMBED_BATCH_SIZE", "BATCH_SIZE", default=64)
    max_batch_chars = (
        args.max_batch_chars
        if args.max_batch_chars is not None
        else env_int("EMBED_MAX_BATCH_CHARS", default=8000)
    )
    max_text_chars = (
        args.max_text_chars
        if args.max_text_chars is not None
        else env_int("EMBED_MAX_TEXT_CHARS", default=4000)
    )
    concurrency = args.concurrency if args.concurrency is not None else env_int("CONCURRENCY", default=4)
    diff_model = args.diff_model or env_str("DIFF_MODEL", default="gpt-4o-mini") or "gpt-4o-mini"
    use_json_object = not (args.no_json_object or env_bool("NO_JSON_OBJECT", default=False))

    embed_api_key = args.api_key or env_str("EMBED_API_KEY", "OPENAI_API_KEY")
    embed_base_url = args.base_url or env_str("EMBED_BASE_URL", "OPENAI_BASE_URL")
    if not embed_api_key:
        raise ValueError("API 키가 필요합니다 (--api-key 또는 .env/환경변수 EMBED_API_KEY, OPENAI_API_KEY).")
    embed_client = AsyncOpenAI(api_key=embed_api_key, base_url=embed_base_url)

    diff_api_key = args.api_key or env_str("DIFF_API_KEY", "OPENAI_API_KEY")
    diff_base_url = args.base_url or env_str("DIFF_BASE_URL", "OPENAI_BASE_URL")
    if args.with_diff and not diff_api_key:
        raise ValueError("--with-diff에는 API 키가 필요합니다 (--api-key 또는 DIFF_API_KEY, OPENAI_API_KEY).")
    diff_client = (
        embed_client
        if (diff_api_key == embed_api_key and diff_base_url == embed_base_url)
        else AsyncOpenAI(api_key=diff_api_key, base_url=diff_base_url)
    )

    # 백엔드 로드
    store: LocalVectorStore | PgVectorStore
    if args.backend == "local":
        store = LocalVectorStore(index_dir)
        store.load()
        embed_model = args.embed_model or env_str("EMBED_MODEL") or store.meta.get("embed_model", "text-embedding-3-small")
    else:
        dsn = args.dsn or env_str("DATABASE_URL")
        if not dsn:
            raise ValueError("pgvector 백엔드에는 --dsn 또는 DATABASE_URL이 필요합니다.")
        store = PgVectorStore(dsn)
        store.load_stats()
        embed_model = args.embed_model or env_str("EMBED_MODEL", default="text-embedding-3-small") or "text-embedding-3-small"

    cfg = ScorerConfig(
        residual_tau=args.residual_tau,
        combo_lambda=args.combo_lambda,
        bayes_alpha=args.bayes_alpha,
        min_books_for_ibf=args.min_books_for_ibf,
    )

    web_enabled, web_host, web_port, keep_web, open_browser = _resolve_web_options(args)
    monitor: Optional[MatcherMonitor] = None
    web_server = None
    web_url: Optional[str] = None
    if web_enabled:
        monitor = MatcherMonitor(mode="match")
        monitor.set_config(
            config={
                "backend": args.backend,
                "embed_model": embed_model,
                "diff_model": diff_model,
                "with_diff": args.with_diff,
                "query_file": query_path.name,
                "n_books": store.n_books,
                "concurrency": concurrency,
            },
            output_path=str(out_path),
        )
        monitor.init_match_items(query_records)
        web_server = create_matcher_web_server(monitor, host=web_host, port=web_port)
        web_url = web_server.start(open_browser=open_browser)
        print(f"[Web UI] 실시간 매칭 대시보드: {web_url}")
        if loaded_env:
            monitor.log(f".env 로드됨: {loaded_env}", phase="system")

    try:
        # Phase 1) 쿼리 시험지 전체 배치 임베딩
        l1_texts = [build_layer1_text(r) for r in query_records]
        l3_texts = [build_layer3_text(r) for r in query_records]
        q_step_texts: list[str] = []
        q_step_slices: list[tuple[int, int]] = []
        for r in query_records:
            s_start = len(q_step_texts)
            for st in r["ir"]["layer2_dag"].get("steps", []):
                q_step_texts.append(build_step_text(st))
            q_step_slices.append((s_start, len(q_step_texts)))

        embed_msg = f"[Match] 기출 {len(query_records)}문항 임베딩 중... (model={embed_model})"
        print(embed_msg)
        if monitor is not None:
            monitor.start_phase("embed", message=embed_msg)
            monitor.init_embed_streams(
                [
                    ("l1", "Layer 1", count_batches(l1_texts, batch_size, max_batch_chars, max_text_chars)),
                    ("l3", "Layer 3", count_batches(l3_texts, batch_size, max_batch_chars, max_text_chars)),
                    ("steps", "Layer 2 Steps", count_batches(q_step_texts, batch_size, max_batch_chars, max_text_chars)),
                ]
            )
            monitor.log(embed_msg, phase="embed")

        q_l1_vecs, q_l3_vecs, q_all_step_vecs = await asyncio.gather(
            embed_texts_batch(
                embed_client,
                l1_texts,
                embed_model,
                batch_size,
                concurrency,
                max_batch_chars=max_batch_chars,
                max_text_chars=max_text_chars,
                on_batch_done=(lambda: monitor.advance_embed_stream("l1")) if monitor else None,
                on_retry=(lambda m: monitor.log(m, level="warn", phase="embed")) if monitor else None,
            ),
            embed_texts_batch(
                embed_client,
                l3_texts,
                embed_model,
                batch_size,
                concurrency,
                max_batch_chars=max_batch_chars,
                max_text_chars=max_text_chars,
                on_batch_done=(lambda: monitor.advance_embed_stream("l3")) if monitor else None,
                on_retry=(lambda m: monitor.log(m, level="warn", phase="embed")) if monitor else None,
            ),
            embed_texts_batch(
                embed_client,
                q_step_texts,
                embed_model,
                batch_size,
                concurrency,
                max_batch_chars=max_batch_chars,
                max_text_chars=max_text_chars,
                on_batch_done=(lambda: monitor.advance_embed_stream("steps")) if monitor else None,
                on_retry=(lambda m: monitor.log(m, level="warn", phase="embed")) if monitor else None,
            ),
        )
        if monitor is not None:
            monitor.finish_phase("embed", message=f"{len(query_records)}문항 · {len(q_step_texts)}단계 임베딩 완료")

        # Phase 2) Pass 1: 개별 문항별 1차 하이브리드 스코어링 (앵커 문항 식별용)
        if monitor is not None:
            monitor.start_phase("pass1", total=len(query_records), message="1차 하이브리드 후보 검색 및 스코어링 중...")

        per_item_state: list[dict[str, Any]] = []
        anchor_book_counts: Counter[str] = Counter()

        for idx, rec in enumerate(query_records):
            s_start, s_end = q_step_slices[idx]
            q_steps = rec["ir"]["layer2_dag"].get("steps", [])
            q_svecs = (
                q_all_step_vecs[s_start:s_end]
                if s_end > s_start
                else np.zeros((0, q_l1_vecs.shape[1]), dtype=np.float32)
            )
            q_tokens = extract_sparse_fingerprints(rec)

            cands = store.retrieve_candidates(q_l1_vecs[idx], q_l3_vecs[idx], q_svecs, top_k=args.top_k)
            cand_pool = {(c.doc_id, c.item_key): c for c in cands}

            scored_list: list[tuple[SourceCandidate, list[StepMatchDetail]]] = []
            for c in cands:
                sc, aligns = score_single_candidate(
                    q_l1_vec=q_l1_vecs[idx],
                    q_l3_vec=q_l3_vecs[idx],
                    q_tokens=q_tokens,
                    q_steps=q_steps,
                    q_step_vecs=q_svecs,
                    cand=c,
                    token_df_books=store.token_df_books,
                    n_books=store.n_books,
                    cfg=cfg,
                )
                scored_list.append((sc, aligns))

            scored_list.sort(key=lambda x: x[0].raw_combined_score, reverse=True)
            ranked_scs = [x[0] for x in scored_list]
            margin_raw, _ = compute_cross_book_margin(ranked_scs)

            is_anchor = False
            if ranked_scs:
                top1 = ranked_scs[0]
                is_anchor = (
                    top1.raw_combined_score >= 0.72
                    and top1.avg_ibf >= cfg.universal_ibf_thresh
                    and (margin_raw >= 0.05 or store.n_books < cfg.min_books_for_ibf)
                )
                if is_anchor:
                    anchor_book_counts[top1.doc_id] += 1

            if monitor is not None:
                monitor.update_match_item(rec["item_key"], status="pass1_done", is_anchor=is_anchor)
                monitor.update_phase(
                    "pass1",
                    completed=idx + 1,
                    message=f"{rec['item_key']} 스코어링 완료 (후보 {len(cands)}개)",
                )

            per_item_state.append(
                {
                    "rec": rec,
                    "q_steps": q_steps,
                    "q_svecs": q_svecs,
                    "cand_pool": cand_pool,
                    "scored_list": scored_list,
                }
            )

        # 시험지 단위 교재 사전 확률 P(Book_m | Exam) 계산 (Laplace 스무딩)
        total_anchors = sum(anchor_book_counts.values())
        n_books_eff = max(1, store.n_books)
        book_priors: dict[str, float] = {}
        if total_anchors >= 2 and store.n_books >= 2:
            denom = total_anchors + n_books_eff * 0.5
            for b, cnt in anchor_book_counts.items():
                book_priors[b] = (cnt + 0.5) / denom
            default_prior = 0.5 / denom
            bayes_msg = f"[Bayes] 앵커 {total_anchors}문항 기반 시험지 사전 확률 추정: {dict(anchor_book_counts)}"
            print(bayes_msg)
            if monitor is not None:
                monitor.log(bayes_msg, phase="pass1")
        else:
            default_prior = 1.0 / n_books_eff

        if monitor is not None:
            monitor.set_bayes_info({"total_anchors": total_anchors, "anchor_books": dict(anchor_book_counts)})
            monitor.finish_phase("pass1", message=f"{len(query_records)}문항 완료 · 앵커 {total_anchors}문항")

        # Phase 3) Pass 2: 베이즈 재정렬(보편 유형 제외) + 잔여 단계 검색(조합 변형) + 최종 판정
        if monitor is not None:
            monitor.start_phase("pass2", total=len(query_records), message="베이즈 재정렬 및 잔여 단계 조합 탐색 중...")

        reset_jsonl(out_path)
        final_results: list[MatchResult] = []
        diff_jobs: list[tuple[int, dict, list[CandidateItemData]]] = []

        for idx, st in enumerate(per_item_state):
            rec = st["rec"]
            scored_list = st["scored_list"]
            cand_pool: dict[tuple[str, str], CandidateItemData] = st["cand_pool"]

            if not scored_list:
                res = MatchResult(
                    query_doc_id=rec["doc_id"],
                    query_item_key=rec["item_key"],
                    verdict="ORIGINAL_OR_UNKNOWN",
                    confidence=0.0,
                    surface_inheritance=0.0,
                    logic_preservation=0.0,
                    avg_ibf=0.0,
                    cross_book_margin=0.0,
                )
                final_results.append(res)
                append_jsonl(out_path, res.model_dump())
                if monitor is not None:
                    monitor.update_match_item(rec["item_key"], status="done", **res.model_dump())
                    monitor.update_phase("pass2", completed=idx + 1, message=f"{rec['item_key']} -> {res.verdict}")
                continue

            # 보편 유형 여부 선검사 (IBF 낮고 타교재 마진 작으면 베이즈 개입 차단)
            raw_scs = [x[0] for x in scored_list]
            raw_margin, _ = compute_cross_book_margin(raw_scs)
            is_universal_guard = (
                store.n_books >= cfg.min_books_for_ibf
                and raw_scs[0].avg_ibf < cfg.universal_ibf_thresh
                and raw_margin < cfg.universal_margin_thresh
            )

            bayesian_applied = False
            if total_anchors >= 2 and store.n_books >= 2 and not is_universal_guard:
                bayesian_applied = True
                max_prior = max(book_priors.values()) if book_priors else default_prior
                for sc, _ in scored_list:
                    p_book = book_priors.get(sc.doc_id, default_prior)
                    rel_prior = p_book / max(1e-6, max_prior)
                    boost_factor = 0.85 + 0.15 * (rel_prior ** cfg.bayes_alpha)
                    sc.final_score = round(min(1.0, sc.raw_combined_score * boost_factor), 4)
                scored_list.sort(key=lambda x: x[0].final_score, reverse=True)

            top_sc, top_aligns = scored_list[0]
            ranked_scs = [x[0] for x in scored_list]
            cand_scores_map = {(sc.doc_id, sc.item_key): sc for sc in ranked_scs}
            margin_final, runner_ups = compute_cross_book_margin(ranked_scs)

            # 잔여 단계 검색 (단일 1위가 모든 핵심 단계를 덮지 못할 때 조합 변형 탐색)
            primary_cand = cand_pool[(top_sc.doc_id, top_sc.item_key)]
            combo_sources, final_aligns, combo_gain, combo_logic = run_residual_combo_search(
                store=store,
                q_steps=st["q_steps"],
                q_step_vecs=st["q_svecs"],
                primary_cand=primary_cand,
                primary_sc=top_sc,
                primary_alignments=top_aligns,
                cand_pool=cand_pool,
                cand_scores=cand_scores_map,
                cfg=cfg,
            )

            is_combo = len(combo_sources) > 1
            combo_eff_score = min(
                1.0,
                0.35 * top_sc.surface_score + 0.65 * (combo_logic - cfg.combo_lambda * (len(combo_sources) - 1)),
            ) if is_combo else top_sc.final_score

            verdict = classify_verdict(
                top_sc=top_sc,
                is_combo=is_combo,
                combo_score=combo_eff_score,
                avg_ibf=top_sc.avg_ibf,
                margin=margin_final,
                n_books=store.n_books,
                cfg=cfg,
            )

            res = MatchResult(
                query_doc_id=rec["doc_id"],
                query_item_key=rec["item_key"],
                verdict=verdict,
                confidence=round(combo_eff_score, 4),
                surface_inheritance=top_sc.surface_score,
                logic_preservation=combo_logic if is_combo else top_sc.logic_score,
                avg_ibf=top_sc.avg_ibf,
                cross_book_margin=margin_final,
                bayesian_applied=bayesian_applied,
                primary_sources=combo_sources,
                combo_gain=combo_gain,
                step_alignments=final_aligns,
                runner_up_other_books=runner_ups,
            )
            final_results.append(res)

            will_diff = args.with_diff and verdict in ("SINGLE_SOURCE", "MULTI_SOURCE_COMBO")
            if will_diff:
                src_cand_objs = [
                    cand_pool[(s.doc_id, s.item_key)]
                    for s in combo_sources
                    if (s.doc_id, s.item_key) in cand_pool
                ]
                diff_jobs.append((idx, rec, src_cand_objs))
            else:
                append_jsonl(out_path, res.model_dump())

            if monitor is not None:
                monitor.update_match_item(
                    rec["item_key"],
                    status="matched" if will_diff else "done",
                    **res.model_dump(),
                )
                monitor.update_phase("pass2", completed=idx + 1, message=f"{rec['item_key']} -> {verdict}")

        if monitor is not None:
            monitor.finish_phase("pass2", message=f"{len(final_results)}문항 판정 완료")

        # Phase 4) 선택적 LLM Transformation Diff 병렬 생성
        if diff_jobs:
            diff_msg = f"[Diff] {len(diff_jobs)}문항 변형 연산자 Diff 병렬 생성 중... (model={diff_model})"
            print(diff_msg)
            if monitor is not None:
                monitor.start_phase("diff", total=len(diff_jobs), message=diff_msg)
                monitor.log(diff_msg, phase="diff")

            sem = asyncio.Semaphore(concurrency)
            diff_done = 0

            async def _run_diff(r_idx: int, rec: dict, src_objs: list[CandidateItemData]) -> tuple[int, Optional[TransformationDiff]]:
                nonlocal diff_done
                if monitor is not None:
                    monitor.update_match_item(rec["item_key"], status="diff_running")
                diff = await generate_transformation_diff(
                    diff_client, sem, diff_model, rec, src_objs, use_json_object=use_json_object
                )
                final_results[r_idx].transformation_diff = diff
                append_jsonl(out_path, final_results[r_idx].model_dump())
                diff_done += 1
                if monitor is not None:
                    monitor.update_match_item(
                        rec["item_key"],
                        status="done",
                        transformation_diff=diff.model_dump() if diff else None,
                    )
                    monitor.update_phase("diff", completed=diff_done, message=f"{rec['item_key']} Diff 완료 ({diff_done}/{len(diff_jobs)})")
                    monitor.log(
                        f"Diff 완료: {rec['item_key']} ({', '.join(diff.operators) if diff else '실패'})",
                        level="info" if diff else "warn",
                        phase="diff",
                    )
                return r_idx, diff

            await asyncio.gather(*[_run_diff(r_idx, rec, src_objs) for r_idx, rec, src_objs in diff_jobs])

            if monitor is not None:
                monitor.finish_phase("diff", message=f"{len(diff_jobs)}문항 Diff 생성 완료")
        else:
            if monitor is not None:
                reason = "--with-diff 미지정으로 생략됨" if not args.with_diff else "확정 매칭 문항 없음"
                monitor.skip_phase("diff", message=reason)

        # 저장 및 요약 테이블 출력
        save_jsonl(out_path, [r.model_dump() for r in final_results])
        if monitor is not None:
            monitor.mark_output_saved(str(out_path))
            monitor.log(f"매칭 결과 저장 완료: {out_path}", phase="system")
            monitor.finish_pipeline(success=True)

        print(f"\n[Match] 결과 저장 완료: {out_path}\n")
        print(f"{'기출 문항':<14} {'판정':<20} {'종합':>6} {'표면':>6} {'논리':>6} {'IBF':>5} {'마진':>6}  매칭 출처")
        print("-" * 100)
        for r in final_results:
            srcs = " + ".join(f"{s.doc_id}:{s.item_key}" for s in r.primary_sources) if r.primary_sources else "-"
            print(
                f"{r.query_item_key:<14} {r.verdict:<20} {r.confidence:>6.3f} "
                f"{r.surface_inheritance:>6.3f} {r.logic_preservation:>6.3f} "
                f"{r.avg_ibf:>5.2f} {r.cross_book_margin:>6.3f}  {srcs}"
            )
    except Exception as exc:
        if monitor is not None:
            err_msg = f"{type(exc).__name__}: {exc}"
            monitor.finish_pipeline(success=False, error=err_msg)
            monitor.log(f"매칭 실패: {err_msg}", level="error", phase="system")
        raise
    finally:
        if isinstance(store, PgVectorStore):
            store.close()
        await _shutdown_web_server(web_server, web_url, keep_web)


def cmd_init_pg(args: argparse.Namespace) -> None:
    loaded_env = load_env_file(args.env_file, script_dir=Path(__file__).resolve().parent)
    if loaded_env:
        print(f"[Env] 로드됨: {loaded_env}")

    dsn = args.dsn or env_str("DATABASE_URL")
    embed_dim = args.embed_dim if args.embed_dim is not None else env_int("EMBED_DIM", default=1536)
    if not dsn:
        raise ValueError("--dsn 또는 .env/환경변수 DATABASE_URL이 필요합니다.")
    store = PgVectorStore(dsn)
    try:
        store.init_schema(embed_dim)
        print(f"[init-pg] pgvector 스키마(vector({embed_dim})) 및 HNSW/GIN 인덱스 생성 완료.")
    finally:
        store.close()


# =============================================================================
# 9. CLI 파서
# =============================================================================

def _add_common_env_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--env-file",
        default=None,
        help=".env 파일 경로 (기본: 현재 디렉터리 또는 스크립트 디렉터리의 .env 자동 탐색)",
    )


def _add_web_ui_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-web", action="store_true", help="실시간 진행 상황 Web UI 서버 비활성화 (또는 WEB_UI=false)")
    p.add_argument("--web-host", default=None, help="Web UI 바인딩 호스트 (기본: WEB_HOST / 127.0.0.1)")
    p.add_argument("--web-port", type=int, default=None, help="Web UI 포트 (기본: WEB_PORT / 8765, 사용 중이면 자동 증가)")
    p.add_argument("--open-browser", action="store_true", help="실행 시 기본 브라우저로 Web UI 자동 열기 (또는 OPEN_BROWSER=true)")
    p.add_argument("--keep-web", action="store_true", help="작업 완료 후에도 Ctrl+C까지 Web UI 서버 유지 (또는 KEEP_WEB=true)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="3계층 IR 임베딩·인덱싱 및 출처 매칭 스코어러")
    sub = p.add_subparsers(dest="command", required=True)

    # init-pg
    sp_init = sub.add_parser("init-pg", help="PostgreSQL pgvector 테이블 및 HNSW/GIN 인덱스 생성")
    _add_common_env_args(sp_init)
    sp_init.add_argument("--dsn", default=None, help="PostgreSQL 연결 문자열 (기본: DATABASE_URL)")
    sp_init.add_argument("--embed-dim", type=int, default=None, help="임베딩 벡터 차원 (기본: EMBED_DIM / 1536)")

    # index
    sp_idx = sub.add_parser("index", help="부교재 *.ir3.jsonl 배치 임베딩 + IBF 계산 + 인덱싱")
    _add_common_env_args(sp_idx)
    sp_idx.add_argument("inputs", nargs="+", help="입력 *.ir3.jsonl 파일 또는 글롭 패턴")
    sp_idx.add_argument("--backend", choices=["local", "pgvector"], default="local")
    sp_idx.add_argument("--index-dir", default=None, help="local 모드 인덱스 디렉터리 (기본: INDEX_DIR / ./local_index)")
    sp_idx.add_argument("--dsn", default=None, help="pgvector 모드 DSN (기본: DATABASE_URL)")
    sp_idx.add_argument("--base-url", default=None, help="OpenAI 호환 API Base URL (기본: EMBED_BASE_URL / OPENAI_BASE_URL)")
    sp_idx.add_argument("--api-key", default=None, help="API 키 (기본: EMBED_API_KEY / OPENAI_API_KEY)")
    sp_idx.add_argument("--embed-model", default=None, help="임베딩 모델명 (기본: EMBED_MODEL / text-embedding-3-small)")
    sp_idx.add_argument("--batch-size", type=int, default=None, help="배치 최대 항목 수 (기본: EMBED_BATCH_SIZE / BATCH_SIZE / 64)")
    sp_idx.add_argument("--max-batch-chars", type=int, default=None, help="요청당 최대 총 문자 수 (기본: EMBED_MAX_BATCH_CHARS / 8000)")
    sp_idx.add_argument("--max-text-chars", type=int, default=None, help="단일 텍스트 최대 문자 수 (기본: EMBED_MAX_TEXT_CHARS / 4000)")
    sp_idx.add_argument("--concurrency", type=int, default=None, help="최대 동시 요청 수 (기본: CONCURRENCY / 4)")
    sp_idx.add_argument("--ibf-sim-threshold", type=float, default=0.86, help="동일 추론 단계 판정 코사인 임계치")
    sp_idx.add_argument("--min-books-for-ibf", type=int, default=3, help="IBF 계산 활성화 최소 교재 수")
    _add_web_ui_args(sp_idx)

    # match
    sp_m = sub.add_parser("match", help="학교 기출 *.ir3.jsonl 매칭 (잔여 단계 + IBF + 베이즈 재정렬)")
    _add_common_env_args(sp_m)
    sp_m.add_argument("query_jsonl", help="입력 학교 기출 *.ir3.jsonl 파일")
    sp_m.add_argument("--out", default=None, help="매칭 결과 JSONL 저장 경로 (기본: MATCH_OUT / ./output/match_results.jsonl)")
    sp_m.add_argument("--backend", choices=["local", "pgvector"], default="local")
    sp_m.add_argument("--index-dir", default=None, help="local 모드 인덱스 디렉터리 (기본: INDEX_DIR / ./local_index)")
    sp_m.add_argument("--dsn", default=None, help="pgvector 모드 DSN (기본: DATABASE_URL)")
    sp_m.add_argument("--base-url", default=None, help="OpenAI 호환 API Base URL")
    sp_m.add_argument("--api-key", default=None, help="API 키")
    sp_m.add_argument("--embed-model", default=None, help="임베딩 모델 (local 모드 생략 시 EMBED_MODEL 또는 인덱스 메타 자동 로드)")
    sp_m.add_argument("--batch-size", type=int, default=None, help="배치 최대 항목 수 (기본: EMBED_BATCH_SIZE / BATCH_SIZE / 64)")
    sp_m.add_argument("--max-batch-chars", type=int, default=None, help="요청당 최대 총 문자 수 (기본: EMBED_MAX_BATCH_CHARS / 8000)")
    sp_m.add_argument("--max-text-chars", type=int, default=None, help="단일 텍스트 최대 문자 수 (기본: EMBED_MAX_TEXT_CHARS / 4000)")
    sp_m.add_argument("--concurrency", type=int, default=None, help="최대 동시 요청 수 (기본: CONCURRENCY / 4)")
    sp_m.add_argument("--top-k", type=int, default=30, help="1차 하이브리드 검색 후보 수")
    sp_m.add_argument("--residual-tau", type=float, default=0.72, help="잔여 단계 편입 유사도 임계치")
    sp_m.add_argument("--combo-lambda", type=float, default=0.08, help="조합 출처 개수 페널티 λ")
    sp_m.add_argument("--bayes-alpha", type=float, default=0.45, help="시험지 사전확률 보정 지수 α")
    sp_m.add_argument("--min-books-for-ibf", type=int, default=3)
    sp_m.add_argument("--with-diff", action="store_true", help="매칭 확정 문항에 대해 LLM 변형 연산자 Diff 생성")
    sp_m.add_argument("--diff-model", default=None, help="Diff 진단용 Chat 모델명 (기본: DIFF_MODEL / gpt-4o-mini)")
    sp_m.add_argument(
        "--no-json-object",
        action="store_true",
        help="response_format={'type':'json_object'} 미지원 호환 서버용 비활성화 플래그 (또는 NO_JSON_OBJECT=true)",
    )
    _add_web_ui_args(sp_m)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "init-pg":
        cmd_init_pg(args)
    elif args.command == "index":
        asyncio.run(cmd_index(args))
    elif args.command == "match":
        asyncio.run(cmd_match(args))


if __name__ == "__main__":
    main()
