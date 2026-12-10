#!/usr/bin/env python3
"""
Exam Design DNA Extractor & Predicted Variant Problem Studio
- 총평 리포트 + 문항별 출처 분석 데이터에서 학교별 '시험 출제 설계 DNA'를 추출
- 부교재 인덱스(local_index 또는 pgvector)에서 미출제 핵심 시드 문항을 선별
- 추출된 DNA(변형 연산자·단원 배분·표면/논리 목표·킬러 공식)를 적용해 예상 변형 학습 세트를 병렬 생성
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

import ir3_matcher as matcher
from env_utils import env_bool, env_int, env_str, load_env_file


# =============================================================================
# 1. Pydantic 스키마: 출제 설계 DNA & 예상 변형 학습 문항
# =============================================================================

DifficultyLevel = Literal["기본", "중상", "킬러"]
DifficultyProfile = Literal["balanced", "upper", "killer"]


class DomainWeight(BaseModel):
    domain: str = Field(..., description="세부 단원명 (예: '경우의 수 · 순열과 조합', '이차·연립부등식')")
    weight_pct: int = Field(..., ge=0, le=100, description="시험지 내 출제 비중 (%)")
    keywords: list[str] = Field(default_factory=list, description="시드 문항 탐색용 핵심 키워드 2~5개")
    focus_note: str = Field("", description="이 단원에서 출제자가 즐겨 건드리는 변별 포인트 1문장")


class OperatorProfile(BaseModel):
    operator: str = Field(..., description="변형 연산자명 (예: '조건 강화·케이스 추가', '문항 형식 변환')")
    intensity: int = Field(..., ge=1, le=100, description="출제 빈도/강도 점수 (1~100)")
    how_applied: str = Field(..., description="실제 시험지에서 이 변형을 적용하는 구체적 방식 1문장")


class MutationAxes(BaseModel):
    target_surface_inheritance: int = Field(60, ge=0, le=100, description="목표 표면 계승도 (%)")
    target_logic_preservation: int = Field(70, ge=0, le=100, description="목표 논리 보존도 (%)")
    difficulty_curve: str = Field("표준-중상-킬러 계단형", description="난이도 배치 성향 요약")


class ExamDesignDNA(BaseModel):
    dna_name: str = Field(..., description="시험 출제 DNA 별칭 (예: '조건 누적·역발상 마플 변형형')")
    dna_tagline: str = Field(..., description="이 학교 출제자의 설계 철학을 압축한 1문장")
    target_books: list[str] = Field(default_factory=list, description="핵심 출처 부교재 목록")
    domain_weights: list[DomainWeight] = Field(default_factory=list, description="단원별 출제 비중 및 포커스")
    operator_profile: list[OperatorProfile] = Field(default_factory=list, description="주요 변형 연산자 프로파일")
    mutation_axes: MutationAxes = Field(default_factory=MutationAxes)
    killer_recipes: list[str] = Field(default_factory=list, description="최상위 변별 문항 제작 공식 2~4개")
    mutation_prompt_rules: list[str] = Field(
        default_factory=list,
        description="변형 문제 생성 시 반드시 지켜야 할 출제 지침 3~5개",
    )


class SeedReference(BaseModel):
    doc_id: str
    item_key: str
    section: Optional[str] = None
    domain: Optional[str] = None
    problem_text: str = ""
    solution_text: str = ""
    selection_reason: str = ""


class _GeneratedVariantPayload(BaseModel):
    domain: str = Field(..., description="단원명")
    question_format: Literal["multiple_choice", "short_answer"] = Field(..., description="문항 형식")
    dna_operators_applied: list[str] = Field(..., description="실제 적용한 변형 연산자 1~3개")
    dna_rationale: str = Field(..., description="이 시험지 DNA 관점에서 왜 출제 가능성이 높은지 1문장 설명")
    problem_text: str = Field(..., description="완성된 예상 변형 문항 본문 (LaTeX $...$ / $$...$$ 사용)")
    choices: list[str] = Field(
        default_factory=list,
        description="객관식이면 ①~⑤ 5개 선지, 단답형이면 빈 배열 []",
    )
    answer: str = Field(..., description="최종 정답 (객관식이면 '③'처럼 원문자 또는 값, 단답형이면 정확한 수치/식)")
    hint: str = Field(..., description="정답을 직접 스포일러하지 않고 핵심 발상(Lemma)을 떠올리게 하는 1~2문장 힌트")
    solution_text: str = Field(..., description="단계별 검산 완료된 표준 풀이 (LaTeX 포함)")
    common_trap: str = Field(..., description="이 변형에서 학생들이 자주 틀리는 경계·케이스 함정 1문장")
    verification_note: str = Field("", description="최종 답과 선지/조건 일치 여부를 검산한 짧은 메모")


class PredictedVariantProblem(BaseModel):
    problem_id: str
    order: int
    difficulty: DifficultyLevel
    domain: str
    question_format: Literal["multiple_choice", "short_answer"]
    dna_operators_applied: list[str] = Field(default_factory=list)
    dna_rationale: str = ""
    problem_text: str
    choices: list[str] = Field(default_factory=list)
    answer: str
    hint: str = ""
    solution_text: str
    common_trap: str = ""
    verification_note: str = ""
    seed_sources: list[SeedReference] = Field(default_factory=list)


class StudySetResult(BaseModel):
    exam_name: str
    generated_at: str
    options: dict[str, Any] = Field(default_factory=dict)
    dna: ExamDesignDNA
    problems: list[PredictedVariantProblem] = Field(default_factory=list)


# =============================================================================
# 2. 프롬프트 정의
# =============================================================================

DNA_SYSTEM_PROMPT = """당신은 한국 고등학교 수학 내신 기출의 '출제 설계 DNA'를 역설계하는 수석 출제 분석가입니다.
주어진 시험지 총평 리포트와 문항별 출처·변형 분석 데이터를 종합하여,
이 학교 출제자의 고유한 문제 변형 공식(Exam Design DNA)을 구조화된 JSON으로 추출하세요.

[작성 원칙]
1. 막연한 일반론 대신 실제 시험지 수치·단원·변형 연산자·킬러 문항 패턴에 근거해 구체적으로 설계하세요.
2. domain_weights의 weight_pct 합은 대략 100이 되도록 구성하고, 각 단원의 keywords에는 부교재에서 관련 문항을 찾을 수 있는 한국어 수학 키워드 2~5개를 넣으세요.
3. operator_profile은 실제 관찰된 변형 연산자를 강도(1~100) 순으로 3~6개 정리하세요.
4. killer_recipes와 mutation_prompt_rules는 그대로 AI 변형 문제 출제 엔진에 투입되어도 즉시 실전 내신 문항이 나올 만큼 구체적이어야 합니다.
5. 출력은 지정된 JSON 스키마의 순수 JSON 객체 하나만 반환하세요."""


VARIANT_SYSTEM_PROMPT = """당신은 한국 고등학교 수학 내신 1등급 변별 문항을 설계하는 베테랑 수학 교사입니다.
주어진 [시험 출제 설계 DNA]와 부교재의 [미출제 시드 문항]을 바탕으로,
실제 해당 학교의 다음 내신 시험에 나올 법한 고품질 예상 변형 문항 1개를 제작하세요.

[출제 및 검산 엄수 규칙]
1. 시드 문항의 핵심 수학적 발상(Lemma)은 계승하되, 지정된 [적용 변형 연산자]와 [출제 DNA 규칙]을 반영해 겉모습·조건·질문 방식을 자연스럽게 변형하세요. 시드 문항을 그대로 베끼지 마세요.
2. **수학적 완벽성과 자가 검산 필수**:
   - 모든 조건이 모순 없이 유일한 정답을 갖도록 숫자와 부등호를 설계하세요.
   - 반드시 풀이 끝까지 직접 계산해 최종 답을 확정하고, 객관식이라면 정확히 하나의 선지(①~⑤)에 정답이 들어가고 나머지 4개 오답 선지도 그럴듯한 오개념(부호 실수, 경계 누락 등)으로 구성하세요.
   - 도형/그림 이미지가 없으면 풀 수 없는 문항은 절대 만들지 마세요. 필요한 기하·그래프 정보는 텍스트와 좌표/식으로 완전히 자족적으로 서술하세요.
3. 모든 수식은 반드시 LaTeX($...$ 또는 $$...$$)로 작성하고, JSON 문자열 내 백슬래시는 이중 이스케이프(\\\\)하세요.
4. hint는 답을 알려주지 말고 첫 번째 핵심 발상만 짚어 주세요.
5. common_trap에는 이 변형으로 인해 생기는 실수 포인트를 정확히 적어 주세요.
6. 출력은 지정된 JSON 스키마의 순수 JSON 객체 하나만 반환하세요."""


# =============================================================================
# 3. 출제 설계 DNA 추출 (LLM + 통계 기반 폴백)
# =============================================================================

def build_fallback_exam_dna(snapshot: dict[str, Any]) -> ExamDesignDNA:
    """통계 및 총평 리포트 기반 폴백 출제 설계 DNA 생성."""
    items = snapshot.get("items") or []
    book_summary = snapshot.get("book_summary") or []
    exec_rep = snapshot.get("executive_report") or {}

    target_books = [b["doc_id"] for b in book_summary[:3]]
    matched_items = [it for it in items if it.get("verdict") in ("SINGLE_SOURCE", "MULTI_SOURCE_COMBO")]

    avg_surface = round(
        (sum(float(it.get("surface_inheritance") or 0.0) for it in matched_items) / max(1, len(matched_items))) * 100
    ) if matched_items else 62
    avg_logic = round(
        (sum(float(it.get("logic_preservation") or 0.0) for it in matched_items) / max(1, len(matched_items))) * 100
    ) if matched_items else 68

    # Domain weights (group by mid-level chapter if available, and normalize top 6 to 100%)
    raw_dom_counter: Counter[str] = Counter()
    dom_keywords: dict[str, set[str]] = {}
    for it in items:
        raw_d = (it.get("domain") or "").strip()
        if not raw_d:
            continue
        parts = [p.strip() for p in raw_d.split("_") if p.strip()]
        if len(parts) >= 3:
            group_d = parts[1]
        elif len(parts) == 2:
            group_d = parts[1]
        else:
            group_d = raw_d
        raw_dom_counter[group_d] += 1
        dom_keywords.setdefault(group_d, set()).update(parts)

    top_doms = raw_dom_counter.most_common(6)
    top_sum = max(1, sum(c for _, c in top_doms))
    domain_weights: list[DomainWeight] = []
    allocated = 0
    for idx_d, (dom, cnt) in enumerate(top_doms):
        kws = sorted(dom_keywords.get(dom, {dom}))[:5]
        if idx_d == len(top_doms) - 1:
            pct = max(5, 100 - allocated)
        else:
            pct = max(5, round((cnt / top_sum) * 100))
            allocated += pct
        domain_weights.append(
            DomainWeight(
                domain=dom,
                weight_pct=pct,
                keywords=kws,
                focus_note=f"기출 {cnt}문항 출제 영역으로 조건 변형 및 케이스 분류 집중 대비 필요",
            )
        )
    if not domain_weights:
        domain_weights = [
            DomainWeight(domain="핵심 단원", weight_pct=100, keywords=["다항식", "방정식", "경우의수"], focus_note="교재 핵심 대표 유형 중심")
        ]

    # Operator profile
    op_counter: Counter[str] = Counter()
    for it in items:
        for op in ((it.get("transformation_diff") or {}).get("operators") or []):
            op_counter[op.replace("_", " ")] += 1

    max_op = max(op_counter.values()) if op_counter else 1
    op_profiles = [
        OperatorProfile(
            operator=op,
            intensity=max(20, min(100, round((cnt / max_op) * 100))),
            how_applied=f"기출 분석에서 {cnt}회 관찰된 핵심 변형 축",
        )
        for op, cnt in op_counter.most_common(5)
    ]
    if not op_profiles:
        op_profiles = [
            OperatorProfile(operator="수치 계수 변형", intensity=85, how_applied="원본 문항의 계수·상수를 조정해 재계산 유도"),
            OperatorProfile(operator="조건 강화 케이스추가", intensity=75, how_applied="정수 조건·범위 제한을 추가해 경우 나누기 요구"),
            OperatorProfile(operator="문항형식 변환", intensity=65, how_applied="객관식/단답형 및 출력값 합산 형태로 전환"),
        ]

    top_op_label = op_profiles[0].operator
    book_label = target_books[0].split()[0] if target_books else "부교재"
    dna_name = f"{top_op_label} 중심 {book_label} 변형 DNA"
    dna_tagline = exec_rep.get("headline") or (
        f"표면 계승 {avg_surface}% · 논리 보존 {avg_logic}% 비율로 부교재 핵심 발상을 비트는 출제 스타일"
    )

    killer_recipes = [
        f"핵심 풀이 발상은 유지하되 '{op_profiles[0].operator}'을 적용해 경계 조건과 케이스 분류를 강제",
        "원본의 직접 값을 묻지 않고 최댓값·최솟값의 합이나 매개변수 범위 조건으로 출력을 역발상 치환",
        "두 개의 인접 개념(또는 보조 조건)을 한 문항에 결합해 다단계 추론을 요구",
    ]

    rules = [
        f"평균 표면 계승도 {avg_surface}% 수준으로 문항 외형과 숫자·표현은 새롭게 바꾸되, 논리 보존도 {avg_logic}% 수준으로 시드의 핵심 발상(Lemma)은 유지한다.",
        f"상위 변형 연산자({', '.join(o.operator for o in op_profiles[:3])}) 중 1~3개를 조합해 적용한다.",
        "도형 그림 없이 텍스트와 수식만으로 조건이 완전히 결정되도록 작성한다.",
        "정답이 정수 또는 깔끔한 유리수/기약분수로 떨어지도록 계수를 검산한다.",
    ]

    return ExamDesignDNA(
        dna_name=dna_name,
        dna_tagline=dna_tagline,
        target_books=target_books,
        domain_weights=domain_weights,
        operator_profile=op_profiles,
        mutation_axes=MutationAxes(
            target_surface_inheritance=avg_surface,
            target_logic_preservation=avg_logic,
            difficulty_curve="표준-중상-킬러 계단형 변별 구조",
        ),
        killer_recipes=killer_recipes,
        mutation_prompt_rules=rules,
    )


async def extract_exam_design_dna(
    client: Optional[AsyncOpenAI],
    model: str,
    snapshot: dict[str, Any],
    use_json_object: bool = True,
) -> ExamDesignDNA:
    fallback = build_fallback_exam_dna(snapshot)
    if client is None:
        return fallback

    items = snapshot.get("items") or []
    exec_rep = snapshot.get("executive_report") or {}
    book_summary = snapshot.get("book_summary") or []
    exam_name = (snapshot.get("config") or {}).get("exam_name", "시험지")

    compact_items = [
        {
            "item_key": it["item_key"],
            "domain": it.get("domain"),
            "verdict": it.get("verdict"),
            "surface": it.get("surface_inheritance"),
            "logic": it.get("logic_preservation"),
            "operators": ((it.get("transformation_diff") or {}).get("operators") or []),
            "diff_summary": ((it.get("transformation_diff") or {}).get("summary") or ""),
        }
        for it in items
    ]

    schema_hint = json.dumps(ExamDesignDNA.model_json_schema(), ensure_ascii=False)
    user_prompt = (
        f"[시험지명] {exam_name}\n"
        f"[출처 교재 요약] {json.dumps(book_summary, ensure_ascii=False)}\n"
        f"[총평 리포트]\n{json.dumps(exec_rep, ensure_ascii=False)}\n\n"
        f"[문항별 변형 데이터]\n{json.dumps(compact_items, ensure_ascii=False)}\n\n"
        f"위 시험지의 출제 설계 DNA를 아래 JSON 스키마에 맞춰 추출하세요.\n\n"
        f"Schema:\n{schema_hint}"
    )

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": DNA_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        resp = await client.chat.completions.create(**kwargs)
        raw = resp.choices[0].message.content or "{}"
        parsed = ExamDesignDNA.model_validate(matcher.parse_json_resilient(raw))
        if not parsed.target_books and fallback.target_books:
            parsed.target_books = fallback.target_books
        if not parsed.domain_weights:
            parsed.domain_weights = fallback.domain_weights
        if not parsed.operator_profile:
            parsed.operator_profile = fallback.operator_profile
        return parsed
    except Exception as exc:
        print(f"[DNA] LLM 추출 실패, 통계 기반 DNA로 대체: {exc}", file=sys.stderr)
        return fallback


# =============================================================================
# 4. 미출제 핵심 시드 문항 선별 (Indexed Corpus 기반)
# =============================================================================

@dataclass
class GenerationSlot:
    order: int
    problem_id: str
    difficulty: DifficultyLevel
    target_book: Optional[str]
    target_domain: str
    domain_keywords: list[str]
    question_format: Literal["multiple_choice", "short_answer"]
    target_operators: list[str]
    use_combo: bool


_NON_PROBLEM_PATTERNS = re.compile(
    r"(에 대한 용어|의 뜻과 성질|기본 개념|개념 익히기|공식 정리|용어 정리|마플특강 개념)",
    re.IGNORECASE,
)


def _is_good_seed_item(item: dict[str, Any]) -> bool:
    pt = (item.get("problem_text") or "").strip()
    if len(pt) < 35:
        return False
    if _NON_PROBLEM_PATTERNS.search(pt[:80]):
        return False
    # Exclude figure-dependent items that cannot be understood without an image unless self-contained
    if any(tok in pt for tok in ("그림과 같이", "오른쪽 그림", "아래 그림", "다음 그림")):
        # Allow if problem is long enough to describe coordinates/topology, otherwise skip
        if len(pt) < 120:
            return False
    steps = (item.get("ir") or {}).get("layer2_dag", {}).get("steps", [])
    if not steps:
        return False
    return True


def _item_text_bag(item: dict[str, Any]) -> str:
    l1 = (item.get("ir") or {}).get("layer1_slots") or {}
    l3 = (item.get("ir") or {}).get("layer3_fingerprints") or {}
    parts = [
        item.get("domain") or "",
        item.get("section") or "",
        l1.get("domain") or "",
        l1.get("canonical_problem_summary") or "",
        " ".join(l3.get("concept_tags") or []),
    ]
    return " ".join(parts).lower()


def _core_step_count(item: dict[str, Any]) -> int:
    steps = (item.get("ir") or {}).get("layer2_dag", {}).get("steps", [])
    return sum(1 for s in steps if s.get("weight_hint") == "core")


def build_generation_slots(
    dna: ExamDesignDNA,
    count: int = 8,
    difficulty_profile: DifficultyProfile = "balanced",
    focus_domain: Optional[str] = None,
    book_summary: Optional[list[dict[str, Any]]] = None,
    focus_book: Optional[str] = None,
) -> list[GenerationSlot]:
    count = max(1, min(20, count))

    # Difficulty distribution by profile
    if difficulty_profile == "killer":
        diff_seq: list[DifficultyLevel] = ["중상" if i < count // 3 else "킬러" for i in range(count)]
    elif difficulty_profile == "upper":
        n_basic = max(0, count // 6)
        n_killer = max(1, count // 3)
        n_upper = max(0, count - n_basic - n_killer)
        diff_seq = ["기본"] * n_basic + ["중상"] * n_upper + ["킬러"] * n_killer
    else:  # balanced
        n_basic = max(1, round(count * 0.25))
        n_killer = max(1, round(count * 0.25))
        n_upper = max(0, count - n_basic - n_killer)
        diff_seq = ["기본"] * n_basic + ["중상"] * n_upper + ["킬러"] * n_killer
    diff_seq = diff_seq[:count]

    # Source textbook allocation proportional to exam's actual book_summary
    chosen_books: list[Optional[str]] = []
    if focus_book:
        chosen_books = [focus_book] * count
    elif book_summary:
        total_b = sum(max(1, int(b.get("count", 1))) for b in book_summary)
        for b in book_summary:
            alloc = max(1, round(count * max(1, int(b.get("count", 1))) / total_b))
            chosen_books.extend([b["doc_id"]] * alloc)
        chosen_books = chosen_books[:count]
        while len(chosen_books) < count:
            chosen_books.append(book_summary[0]["doc_id"])
    elif dna.target_books:
        chosen_books = [dna.target_books[i % len(dna.target_books)] for i in range(count)]
    else:
        chosen_books = [None] * count

    # Domain allocation
    doms = dna.domain_weights or [DomainWeight(domain="핵심 단원", weight_pct=100, keywords=[])]
    if focus_domain:
        matched_dw = next((d for d in doms if focus_domain.lower() in d.domain.lower()), None)
        chosen_doms = [matched_dw or DomainWeight(domain=focus_domain, weight_pct=100, keywords=[focus_domain])] * count
    else:
        chosen_doms = []
        total_w = sum(max(1, d.weight_pct) for d in doms)
        for d in doms:
            alloc = max(1, round(count * max(1, d.weight_pct) / total_w))
            chosen_doms.extend([d] * alloc)
        while len(chosen_doms) < count:
            chosen_doms.append(doms[len(chosen_doms) % len(doms)])
        chosen_doms = chosen_doms[:count]
        by_dom: dict[str, list[DomainWeight]] = {}
        for d in chosen_doms:
            by_dom.setdefault(d.domain, []).append(d)
        interleaved: list[DomainWeight] = []
        while any(by_dom.values()):
            for k in list(by_dom.keys()):
                if by_dom[k]:
                    interleaved.append(by_dom[k].pop(0))
        chosen_doms = interleaved[:count]

    ops_ranked = [o.operator for o in sorted(dna.operator_profile, key=lambda x: -x.intensity)]
    if not ops_ranked:
        ops_ranked = ["수치 계수 변형", "조건 강화 케이스추가", "문항형식 변환"]
    has_combo_dna = any("다중" in op or "결합" in op for op in ops_ranked)

    slots: list[GenerationSlot] = []
    for idx in range(count):
        diff = diff_seq[idx]
        dw = chosen_doms[idx]
        q_fmt: Literal["multiple_choice", "short_answer"] = (
            "short_answer" if (idx % 3 == 2 or (diff == "킬러" and idx % 2 == 1)) else "multiple_choice"
        )
        if diff == "기본":
            slot_ops = ops_ranked[:1]
            use_combo = False
        elif diff == "중상":
            slot_ops = ops_ranked[:2]
            use_combo = False
        else:
            slot_ops = ops_ranked[:3]
            use_combo = has_combo_dna

        slots.append(
            GenerationSlot(
                order=idx,
                problem_id=f"P{idx + 1:02d}",
                difficulty=diff,
                target_book=chosen_books[idx],
                target_domain=dw.domain,
                domain_keywords=dw.keywords or [dw.domain],
                question_format=q_fmt,
                target_operators=slot_ops,
                use_combo=use_combo,
            )
        )
    return slots


def _extract_exam_tendency_signals(
    snapshot: dict[str, Any],
    corpus_by_uid: dict[tuple[str, str], dict[str, Any]],
) -> tuple[Counter[str], Counter[str]]:
    """기출에서 매칭된 부교재 문항들의 단원(section) 및 개념 태그(concept_tags) 경향 집계."""
    section_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    for it in snapshot.get("items") or []:
        for src in it.get("primary_sources") or []:
            uid = (src.get("doc_id", ""), src.get("item_key", ""))
            book_it = corpus_by_uid.get(uid)
            if not book_it:
                continue
            sec = (book_it.get("section") or "").strip().lower()
            if sec:
                section_counts[sec] += 1
            tags = (book_it.get("ir") or {}).get("layer3_fingerprints", {}).get("concept_tags") or []
            for t in tags:
                if t and str(t).strip():
                    tag_counts[str(t).strip().lower()] += 1
    return section_counts, tag_counts


def select_seeds_for_slots(
    corpus_items: list[dict[str, Any]],
    used_uids: set[tuple[str, str]],
    dna: ExamDesignDNA,
    slots: list[GenerationSlot],
    snapshot: Optional[dict[str, Any]] = None,
    rng_seed: Optional[int] = None,
) -> list[tuple[GenerationSlot, dict[str, Any], str, Optional[dict[str, Any]], str]]:
    """
    출처 부교재에서 기출 경향(단원 비중·출처 교재·매칭 섹션/개념태그·난이도)에 맞춰
    기출에 아직 출제되지 않은 핵심 시드 문항(1~2개)을 선별.
    """
    rng = random.Random(rng_seed if rng_seed is not None else int(datetime.now().timestamp()))
    target_book_set = set(dna.target_books)
    corpus_by_uid = {(it.get("doc_id", ""), it.get("item_key", "")): it for it in corpus_items}
    exam_sections, exam_tags = (
        _extract_exam_tendency_signals(snapshot, corpus_by_uid) if snapshot else (Counter(), Counter())
    )

    # Strictly prefer unseen items from matched source textbooks first
    unseen_good = [
        it
        for it in corpus_items
        if (it.get("doc_id"), it.get("item_key")) not in used_uids and _is_good_seed_item(it)
    ]
    if target_book_set:
        source_book_pool = [it for it in unseen_good if it.get("doc_id") in target_book_set]
        eligible = source_book_pool if len(source_book_pool) >= len(slots) else unseen_good
    else:
        eligible = unseen_good

    if not eligible:
        eligible = [it for it in corpus_items if (it.get("problem_text") or "").strip()]
    if not eligible:
        raise RuntimeError("출처 부교재 인덱스에서 시드로 사용할 문항을 찾을 수 없습니다.")

    prepared = []
    for it in eligible:
        sec = (it.get("section") or "").strip().lower()
        tags = {
            str(t).strip().lower()
            for t in ((it.get("ir") or {}).get("layer3_fingerprints", {}).get("concept_tags") or [])
            if t and str(t).strip()
        }
        prepared.append((it, _item_text_bag(it), _core_step_count(it), sec, tags))

    picked_uids: set[tuple[str, str]] = set()
    assigned: list[tuple[GenerationSlot, dict[str, Any], str, Optional[dict[str, Any]], str]] = []

    def _score_seed(
        item: dict[str, Any],
        bag: str,
        core_cnt: int,
        sec: str,
        tags: set[str],
        slot: GenerationSlot,
    ) -> tuple[float, str]:
        score = 0.0
        reasons: list[str] = []

        if slot.target_book and item.get("doc_id") == slot.target_book:
            score += 6.0
        elif target_book_set and item.get("doc_id") in target_book_set:
            score += 4.0

        kw_hits = 0
        for kw in slot.domain_keywords + [slot.target_domain]:
            toks = [t for t in re.split(r"[\s·_,/]+", kw.lower()) if len(t) >= 2]
            for t in toks:
                if t in bag:
                    kw_hits += 1
        if kw_hits > 0:
            score += min(7.0, kw_hits * 1.6)
            reasons.append(f"'{slot.target_domain}' 단원 경향 일치")

        if sec and exam_sections.get(sec, 0) > 0:
            score += min(3.0, 1.0 + exam_sections[sec] * 0.5)
            reasons.append("기출 빈출 섹션")

        tag_overlap = [t for t in tags if exam_tags.get(t, 0) > 0]
        if tag_overlap:
            score += min(3.5, len(tag_overlap) * 1.1)
            reasons.append(f"핵심 개념({', '.join(tag_overlap[:2])}) 연계")

        if slot.difficulty == "킬러":
            score += min(4.0, core_cnt * 1.0)
            if core_cnt >= 3:
                reasons.append(f"다단계 추론(핵심 {core_cnt}단계)")
        elif slot.difficulty == "중상":
            score += 2.5 if 2 <= core_cnt <= 4 else 1.0
        else:
            score += 2.5 if 1 <= core_cnt <= 2 else 0.8

        if (item.get("solution_text") or "").strip():
            score += 0.6

        score += rng.uniform(0.0, 1.25)
        reason_str = " · ".join(reasons[:3]) if reasons else "출처 부교재 미출제 핵심 문항"
        return score, reason_str

    for slot in slots:
        ranked = []
        for it, bag, cc, sec, tags in prepared:
            if (it.get("doc_id"), it.get("item_key")) in picked_uids:
                continue
            sc, rsn = _score_seed(it, bag, cc, sec, tags, slot)
            ranked.append((sc, rsn, it))

        if not ranked:
            for it, bag, cc, sec, tags in prepared:
                sc, rsn = _score_seed(it, bag, cc, sec, tags, slot)
                ranked.append((sc, rsn, it))

        ranked.sort(key=lambda x: x[0], reverse=True)
        _, primary_reason, primary = ranked[0]
        picked_uids.add((primary["doc_id"], primary["item_key"]))

        secondary: Optional[dict[str, Any]] = None
        secondary_reason = ""
        if slot.use_combo and len(ranked) >= 2:
            for _, cand_reason, cand in ranked[1:15]:
                if cand.get("item_key") != primary.get("item_key"):
                    secondary = cand
                    secondary_reason = f"조합 결합용 보조 시드 ({cand_reason})"
                    picked_uids.add((cand["doc_id"], cand["item_key"]))
                    break

        assigned.append((slot, primary, primary_reason, secondary, secondary_reason))

    return assigned


# =============================================================================
# 5. 예상 변형 문항 병렬 생성
# =============================================================================

async def generate_single_variant_problem(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    model: str,
    dna: ExamDesignDNA,
    slot: GenerationSlot,
    primary_seed: dict[str, Any],
    primary_reason: str = "",
    secondary_seed: Optional[dict[str, Any]] = None,
    secondary_reason: str = "",
    max_retries: int = 3,
    use_json_object: bool = True,
) -> PredictedVariantProblem:
    schema_hint = json.dumps(_GeneratedVariantPayload.model_json_schema(), ensure_ascii=False)

    def _format_seed(label: str, seed: dict[str, Any]) -> str:
        ir = seed.get("ir") or {}
        l2 = ir.get("layer2_dag") or {}
        steps_txt = "\n".join(
            f"  - {st.get('step_id')}: {st.get('lemma_title')} ({st.get('canonical_math') or st.get('action')})"
            for st in (l2.get("steps") or [])[:5]
        )
        sol_txt = (seed.get("solution_text") or "")[:900]
        return (
            f"[{label}: {seed.get('doc_id')} · {seed.get('item_key')} (단원: {seed.get('domain')})]\n"
            f"원본 문항:\n{seed.get('problem_text', '')}\n"
            + (f"원본 해설:\n{sol_txt}\n" if sol_txt else "")
            + (f"핵심 추론 단계:\n{steps_txt}\n" if steps_txt else "")
        )

    fmt_ko = "객관식 5지선다 (①~⑤)" if slot.question_format == "multiple_choice" else "단답형 (주관식)"
    dna_summary = (
        f"[시험 출제 설계 DNA: {dna.dna_name}]\n"
        f"- 요약: {dna.dna_tagline}\n"
        f"- 목표 변형 축: 표면 계승도 ~{dna.mutation_axes.target_surface_inheritance}%, "
        f"논리 보존도 ~{dna.mutation_axes.target_logic_preservation}%\n"
        f"- 킬러 출제 공식: {'; '.join(dna.killer_recipes)}\n"
        f"- 출제 규칙:\n" + "\n".join(f"  * {r}" for r in dna.mutation_prompt_rules)
    )

    slot_guide = (
        f"[이번 문항 출제 명세]\n"
        f"- 목표 난이도: {slot.difficulty}\n"
        f"- 목표 단원: {slot.target_domain}\n"
        f"- 문항 형식: {fmt_ko} (question_format='{slot.question_format}')\n"
        f"- 필수 적용 변형 연산자: {', '.join(slot.target_operators)}\n"
        + ("- 두 시드 문항의 핵심 조건/발상을 하나의 자연스러운 고난도 문항으로 결합하세요.\n" if secondary_seed else "")
    )

    seed_blocks = _format_seed("시드 문항 1", primary_seed)
    if secondary_seed is not None:
        seed_blocks += "\n" + _format_seed("시드 문항 2 (결합용)", secondary_seed)

    user_prompt = (
        f"{dna_summary}\n\n{slot_guide}\n\n{seed_blocks}\n"
        f"위 DNA와 시드 문항을 바탕으로 실전 내신 예상 변형 문항 1개를 제작하고 검산한 뒤 아래 JSON 스키마로 반환하세요.\n\n"
        f"Schema:\n{schema_hint}"
    )

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0.45,
        "messages": [
            {"role": "system", "content": VARIANT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}

    seed_refs = [
        SeedReference(
            doc_id=str(primary_seed.get("doc_id", "")),
            item_key=str(primary_seed.get("item_key", "")),
            section=primary_seed.get("section"),
            domain=primary_seed.get("domain"),
            problem_text=str(primary_seed.get("problem_text", "")),
            solution_text=str(primary_seed.get("solution_text", "")),
            selection_reason=primary_reason,
        )
    ]
    if secondary_seed is not None:
        seed_refs.append(
            SeedReference(
                doc_id=str(secondary_seed.get("doc_id", "")),
                item_key=str(secondary_seed.get("item_key", "")),
                section=secondary_seed.get("section"),
                domain=secondary_seed.get("domain"),
                problem_text=str(secondary_seed.get("problem_text", "")),
                solution_text=str(secondary_seed.get("solution_text", "")),
                selection_reason=secondary_reason,
            )
        )

    last_err: Optional[Exception] = None
    async with sem:
        for attempt in range(1, max_retries + 1):
            try:
                resp = await client.chat.completions.create(**kwargs)
                raw = resp.choices[0].message.content or "{}"
                payload = _GeneratedVariantPayload.model_validate(matcher.parse_json_resilient(raw))
                # Normalize choices for short_answer
                choices = payload.choices if payload.question_format == "multiple_choice" else []
                return PredictedVariantProblem(
                    problem_id=slot.problem_id,
                    order=slot.order,
                    difficulty=slot.difficulty,
                    domain=payload.domain or slot.target_domain,
                    question_format=payload.question_format,
                    dna_operators_applied=payload.dna_operators_applied or slot.target_operators,
                    dna_rationale=payload.dna_rationale,
                    problem_text=payload.problem_text.strip(),
                    choices=choices,
                    answer=payload.answer.strip(),
                    hint=payload.hint.strip(),
                    solution_text=payload.solution_text.strip(),
                    common_trap=payload.common_trap.strip(),
                    verification_note=payload.verification_note.strip(),
                    seed_sources=seed_refs,
                )
            except (json.JSONDecodeError, ValidationError, Exception) as exc:
                last_err = exc
                wait = min(2 ** attempt, 12)
                print(
                    f"[Variant {slot.problem_id}] 시도 {attempt}/{max_retries} 실패: {exc} ({wait}s 후 재시도)",
                    file=sys.stderr,
                )
                await asyncio.sleep(wait)

    raise RuntimeError(f"[Variant {slot.problem_id}] 생성 실패: {last_err}")


# =============================================================================
# 6. Markdown 학습지 출력 & 전체 오케스트레이션
# =============================================================================

def build_study_markdown(study: StudySetResult) -> str:
    dna = study.dna
    lines: list[str] = [
        f"# 예상 변형 학습지 — `{study.exam_name}`",
        "",
        f"> **출제 설계 DNA**: {dna.dna_name} — {dna.dna_tagline}",
        "",
        "## 1. 추출된 출제 설계 DNA",
        f"- **목표 표면 계승도 / 논리 보존도**: {dna.mutation_axes.target_surface_inheritance}% / {dna.mutation_axes.target_logic_preservation}%",
        f"- **난이도 배치**: {dna.mutation_axes.difficulty_curve}",
        "- **주요 변형 연산자**: " + ", ".join(f"{o.operator}({o.intensity})" for o in dna.operator_profile),
        "- **킬러 출제 공식**:",
    ]
    for rec in dna.killer_recipes:
        lines.append(f"  - {rec}")
    lines.append("")

    lines.append("## 2. 예상 변형 문제")
    for p in study.problems:
        lines.append(f"### {p.problem_id}. [{p.difficulty}] {p.domain}")
        lines.append(f"- **적용 DNA**: {', '.join(p.dna_operators_applied)} — {p.dna_rationale}")
        lines.append("")
        lines.append(p.problem_text)
        if p.choices:
            lines.append("")
            lines.append(" / ".join(p.choices))
        lines.append("")

    lines.append("---")
    lines.append("## 3. 정답 및 상세 해설")
    for p in study.problems:
        seeds = ", ".join(f"`{s.doc_id}:{s.item_key}`" for s in p.seed_sources)
        lines.append(f"### {p.problem_id} 정답: **{p.answer}**")
        lines.append(f"- **원본 시드**: {seeds}")
        if p.hint:
            lines.append(f"- **핵심 힌트**: {p.hint}")
        lines.append("")
        lines.append(p.solution_text)
        if p.common_trap:
            lines.append("")
            lines.append(f"- **주의할 함정**: {p.common_trap}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def load_corpus_items_from_store(store: matcher.LocalVectorStore | matcher.PgVectorStore) -> list[dict[str, Any]]:
    if isinstance(store, matcher.LocalVectorStore):
        return list(store.meta.get("items", []))
    # PgVectorStore fallback: fetch items from ir_items
    rows_out: list[dict[str, Any]] = []
    with store.conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id, item_key, section, problem_number, domain, question_format,
                   problem_text, solution_text, ir_json
            FROM ir_items
            """
        )
        for r in cur.fetchall():
            ir_obj = r[8] if isinstance(r[8], dict) else json.loads(r[8])
            rows_out.append(
                {
                    "doc_id": r[0],
                    "item_key": r[1],
                    "section": r[2],
                    "problem_number": r[3],
                    "domain": r[4],
                    "question_format": r[5],
                    "problem_text": r[6] or "",
                    "solution_text": r[7] or "",
                    "ir": ir_obj,
                }
            )
    return rows_out


async def run_dna_study_generation(
    *,
    client: AsyncOpenAI,
    dna_model: str,
    variant_model: str,
    snapshot: dict[str, Any],
    corpus_items: list[dict[str, Any]],
    count: int = 8,
    difficulty_profile: DifficultyProfile = "balanced",
    focus_domain: Optional[str] = None,
    focus_book: Optional[str] = None,
    concurrency: int = 4,
    use_json_object: bool = True,
    existing_dna: Optional[ExamDesignDNA] = None,
    on_dna: Optional[Callable[[dict[str, Any]], None]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    on_problem: Optional[Callable[[dict[str, Any]], None]] = None,
) -> StudySetResult:
    exam_name = (snapshot.get("config") or {}).get("exam_name") or "시험지"

    # 1) Exam Design DNA 추출 (이미 있으면 재사용 가능)
    if on_progress:
        on_progress(0, count, "총평 리포트에서 시험 출제 설계 DNA 추출 중...")

    dna = existing_dna or await extract_exam_design_dna(
        client=client,
        model=dna_model,
        snapshot=snapshot,
        use_json_object=use_json_object,
    )
    if on_dna:
        on_dna(dna.model_dump())

    # 2) 기출 미출제 부교재 시드 문항 선별 (출처 부교재 + 기출 경향 반영)
    used_uids: set[tuple[str, str]] = set()
    for it in snapshot.get("items") or []:
        for src in it.get("primary_sources") or []:
            used_uids.add((src.get("doc_id", ""), src.get("item_key", "")))

    slots = build_generation_slots(
        dna=dna,
        count=count,
        difficulty_profile=difficulty_profile,
        focus_domain=focus_domain,
        book_summary=snapshot.get("book_summary") or [],
        focus_book=focus_book,
    )
    assigned = select_seeds_for_slots(
        corpus_items=corpus_items,
        used_uids=used_uids,
        dna=dna,
        slots=slots,
        snapshot=snapshot,
    )

    if on_progress:
        on_progress(0, len(assigned), f"출처 부교재 미출제 시드 {len(assigned)}개 선별 완료 · 변형 문제 생성 중...")

    # 3) 병렬 변형 문제 생성 + 스트리밍 콜백
    sem = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(
            generate_single_variant_problem(
                client=client,
                sem=sem,
                model=variant_model,
                dna=dna,
                slot=slot,
                primary_seed=primary,
                primary_reason=primary_reason,
                secondary_seed=secondary,
                secondary_reason=secondary_reason,
                use_json_object=use_json_object,
            )
        )
        for slot, primary, primary_reason, secondary, secondary_reason in assigned
    ]

    completed_problems: list[PredictedVariantProblem] = []
    done_cnt = 0
    for coro in asyncio.as_completed(tasks):
        prob = await coro
        completed_problems.append(prob)
        done_cnt += 1
        if on_problem:
            on_problem(prob.model_dump())
        if on_progress:
            on_progress(done_cnt, len(assigned), f"{prob.problem_id} 생성 완료 ({done_cnt}/{len(assigned)})")

    completed_problems.sort(key=lambda x: x.order)
    return StudySetResult(
        exam_name=exam_name,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        options={
            "count": len(completed_problems),
            "difficulty_profile": difficulty_profile,
            "focus_domain": focus_domain,
            "focus_book": focus_book,
            "dna_model": dna_model,
            "variant_model": variant_model,
        },
        dna=dna,
        problems=completed_problems,
    )


# =============================================================================
# 7. 독립 CLI 진입점
# =============================================================================

async def _cli_main(args: argparse.Namespace) -> None:
    loaded = load_env_file(args.env_file, script_dir=Path(__file__).resolve().parent)
    if loaded:
        print(f"[Env] 로드됨: {loaded}")

    report_json_path = Path(args.report_json).resolve()
    if not report_json_path.is_file():
        raise FileNotFoundError(f"리포트 JSON 파일을 찾을 수 없습니다: {report_json_path}")

    snapshot = json.loads(report_json_path.read_text(encoding="utf-8"))
    stem = (
        report_json_path.name[: -len(".report.json")]
        if report_json_path.name.endswith(".report.json")
        else report_json_path.stem
    )
    out_dir = Path(args.out_dir).resolve() if args.out_dir else report_json_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    index_dir = Path(args.index_dir or env_str("INDEX_DIR", default="./local_index") or "./local_index").resolve()
    store = matcher.LocalVectorStore(index_dir)
    store.load()
    corpus_items = load_corpus_items_from_store(store)

    api_key = args.api_key or env_str("STUDY_API_KEY", "SOLVE_API_KEY", "IR_API_KEY", "OPENAI_API_KEY")
    base_url = args.base_url or env_str("STUDY_BASE_URL", "SOLVE_BASE_URL", "IR_BASE_URL", "OPENAI_BASE_URL")
    if not api_key:
        raise ValueError("API 키가 필요합니다 (--api-key 또는 OPENAI_API_KEY).")

    dna_model = args.dna_model or env_str("REPORT_MODEL", "IR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    variant_model = args.variant_model or env_str("STUDY_MODEL", "SOLVE_MODEL", "IR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    concurrency = args.concurrency if args.concurrency is not None else env_int("CONCURRENCY", default=4)
    use_json_object = not (args.no_json_object or env_bool("NO_JSON_OBJECT", default=False))

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    study = await run_dna_study_generation(
        client=client,
        dna_model=dna_model,
        variant_model=variant_model,
        snapshot=snapshot,
        corpus_items=corpus_items,
        count=args.count,
        difficulty_profile=args.difficulty,
        focus_domain=args.focus_domain,
        focus_book=args.focus_book,
        concurrency=concurrency,
        use_json_object=use_json_object,
        on_dna=lambda d: print(f"[DNA] 추출 완료: {d['dna_name']} — {d['dna_tagline']}"),
        on_progress=lambda cur, tot, msg: print(f"[Study] ({cur}/{tot}) {msg}"),
    )

    study_json_path = out_dir / f"{stem}.dna_study.json"
    study_md_path = out_dir / f"{stem}.study.md"
    study_html_path = out_dir / f"{stem}.study.html"

    study_dict = study.model_dump()
    study_json_path.write_text(json.dumps(study_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    study_md_path.write_text(build_study_markdown(study), encoding="utf-8")

    from tracer_web_ui import render_standalone_html_report

    snapshot["exam_dna"] = study_dict["dna"]
    snapshot["study_set"] = study_dict
    study_html_path.write_text(
        render_standalone_html_report(snapshot, default_page="study"),
        encoding="utf-8",
    )

    print(f"\n[Study] 저장 완료:")
    print(f"  JSON : {study_json_path}")
    print(f"  MD   : {study_md_path}")
    print(f"  HTML : {study_html_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="총평 리포트 -> 시험 출제 설계 DNA 추출 및 예상 변형 문제 생성기")
    p.add_argument("report_json", help="trace_exam_pdf.py가 생성한 *.report.json 경로")
    p.add_argument("--env-file", default=None, help=".env 파일 경로")
    p.add_argument("--index-dir", default=None, help="local_index 경로 (기본: INDEX_DIR / ./local_index)")
    p.add_argument("--out-dir", default=None, help="결과 저장 디렉터리 (기본: report.json과 동일 폴더)")
    p.add_argument("--api-key", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--dna-model", default=None, help="DNA 추출 모델")
    p.add_argument("--variant-model", default=None, help="예상 변형 문제 생성 모델")
    p.add_argument("--count", type=int, default=8, help="생성할 예상 변형 문항 수 (기본: 8)")
    p.add_argument("--difficulty", choices=["balanced", "upper", "killer"], default="balanced", help="난이도 프로필")
    p.add_argument("--focus-domain", default=None, help="특정 단원 집중 출제 (예: '경우의 수')")
    p.add_argument("--focus-book", default=None, help="특정 출처 부교재만 시드로 사용")
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--no-json-object", action="store_true")
    return p


if __name__ == "__main__":
    asyncio.run(_cli_main(build_arg_parser().parse_args()))
