#!/usr/bin/env python3
"""
End-to-End Exam PDF Source Tracer
- Web UI 모드 (인자 없이 실행): 흰색 & 오렌지 Web UI에서 시험지 PDF 드래그 앤 드롭으로 바로 분석
- CLI 모드 (시험지 PDF 경로 지정): OCR -> 병합/자동 해설 -> 3계층 IR -> 출처 매칭 -> 변형 Diff -> 리포트
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

import corpus_manager as corpus_mod
import exam_dna_studio as dna_studio
import ir3_matcher as matcher
import pdf_to_3layer_ir as ir_pipe
from env_utils import env_bool, env_int, env_str, load_env_file
from tracer_web_ui import (
    ExamTracerMonitor,
    create_tracer_web_server,
    render_standalone_html_report,
)


# =============================================================================
# 1. pdf_to_3layer_ir 모니터 어댑터 -> ExamTracerMonitor 통합
# =============================================================================

class _StageMonitorAdapter:
    """Bridges pdf_to_3layer_ir's PipelineMonitor calls onto ExamTracerMonitor."""

    _PHASE_MAP = {
        "render": "render",
        "stage1_ocr": "ocr",
        "solve": "solve",
        "stage2_ir": "ir3",
    }

    def __init__(self, target: ExamTracerMonitor) -> None:
        self._target = target
        self._solve_statuses: dict[str, str] = {}
        self._ir_statuses: dict[str, str] = {}

    def _map(self, phase: str) -> str:
        return self._PHASE_MAP.get(phase, phase)

    def start_phase(self, phase: str, total: int = 0, cached: int = 0, message: str = "") -> None:
        self._target.start_phase(self._map(phase), total=total, cached=cached, message=message)

    def update_phase(self, phase: str, **kwargs: Any) -> None:
        self._target.update_phase(self._map(phase), **kwargs)

    def finish_phase(self, phase: str, status: str = "done", message: str = "") -> None:
        self._target.finish_phase(self._map(phase), status=status, message=message)

    def skip_phase(self, phase: str, message: str = "생략됨") -> None:
        self._target.skip_phase(self._map(phase), message=message)

    def mark_output_saved(self, kind: str) -> None:
        key_map = {"ocr": "ocr", "solved": "solved", "ir": "ir"}
        self._target.mark_output_saved(key_map.get(kind, kind))

    def log(self, message: str, level: str = "info", phase: Optional[str] = None) -> None:
        mapped = self._map(phase) if phase else None
        self._target.log(message, level=level, phase=mapped)

    def init_ocr_pages(self, page_nums: list[int], cached_pages: dict[int, dict[str, Any]]) -> None:
        self._target.init_ocr_pages(page_nums, cached_pages)

    def update_ocr_page(self, page_num: int, status: str, **kwargs: Any) -> None:
        self._target.update_ocr_page(
            page_num,
            status,
            page_type=kwargs.get("page_type"),
            items_count=kwargs.get("items_count"),
            item_keys=kwargs.get("item_keys"),
        )

    def init_solve_items(self, ordered_items: list[dict[str, Any]], cached_items: dict[str, dict[str, Any]]) -> None:
        self._solve_statuses.clear()
        for it in ordered_items:
            key = it["item_key"]
            if key in cached_items:
                self._solve_statuses[key] = "cached"
                info = cached_items[key]
                self._target.update_item(
                    key,
                    stage="solved",
                    answer=info.get("answer") or it.get("answer"),
                    solution_text=info.get("solution_text", ""),
                    solution_generated=True,
                )
            else:
                self._solve_statuses[key] = "pending"
        self._sync_counts("solve", self._solve_statuses)

    def update_solve_item(self, item_key: str, status: str, **kwargs: Any) -> None:
        self._solve_statuses[item_key] = status
        stage_map = {"running": "solving", "retrying": "solving", "done": "solved", "error": "error"}
        updates: dict[str, Any] = {"stage": stage_map.get(status, status)}
        if kwargs.get("answer") is not None:
            updates["answer"] = kwargs["answer"]
        if kwargs.get("solution_text") is not None:
            updates["solution_text"] = kwargs["solution_text"]
            updates["solution_generated"] = True
        if kwargs.get("error") is not None:
            updates["error"] = kwargs["error"]
        self._target.update_item(item_key, **updates)
        self._sync_counts("solve", self._solve_statuses)

    def init_ir_items(self, ordered_items: list[dict[str, Any]], cached_items: dict[str, dict[str, Any]]) -> None:
        self._ir_statuses.clear()
        for it in ordered_items:
            key = it["item_key"]
            if key in cached_items:
                self._ir_statuses[key] = "cached"
                info = cached_items[key]
                self._target.update_item(
                    key,
                    stage="ir_done",
                    domain=info.get("domain"),
                    canonical_summary=info.get("summary"),
                )
            else:
                self._ir_statuses[key] = "pending"
        self._sync_counts("ir3", self._ir_statuses)

    def update_ir_item(self, item_key: str, status: str, **kwargs: Any) -> None:
        self._ir_statuses[item_key] = status
        stage_map = {"running": "ir_running", "retrying": "ir_running", "done": "ir_done", "error": "error"}
        updates: dict[str, Any] = {"stage": stage_map.get(status, status)}
        if kwargs.get("domain") is not None:
            updates["domain"] = kwargs["domain"]
        if kwargs.get("summary") is not None:
            updates["canonical_summary"] = kwargs["summary"]
        if kwargs.get("error") is not None:
            updates["error"] = kwargs["error"]
        self._target.update_item(item_key, **updates)
        self._sync_counts("ir3", self._ir_statuses)

    def _sync_counts(self, phase: str, statuses: dict[str, str]) -> None:
        vals = list(statuses.values())
        self._target.update_phase(
            phase,
            total=len(vals),
            cached=sum(1 for v in vals if v == "cached"),
            completed=sum(1 for v in vals if v in ("done", "cached")),
            active=sum(1 for v in vals if v in ("running", "retrying")),
            failed=sum(1 for v in vals if v == "error"),
        )


# =============================================================================
# 2. Markdown 리포트 & 히스토리 헬퍼
# =============================================================================

VERDICT_KO = {
    "SINGLE_SOURCE": "단일 출처",
    "MULTI_SOURCE_COMBO": "다중 출처 조합",
    "UNIVERSAL_TYPE": "보편 유형",
    "ORIGINAL_OR_UNKNOWN": "자체 출제 / DB 외",
}


def build_markdown_report(
    exam_name: str,
    n_books: int,
    book_summary: list[dict[str, Any]],
    bayes_info: dict[str, Any],
    items_view: list[dict[str, Any]],
) -> str:
    verdict_counts = Counter(it.get("verdict") or "ORIGINAL_OR_UNKNOWN" for it in items_view)
    total = len(items_view)
    matched_cnt = verdict_counts["SINGLE_SOURCE"] + verdict_counts["MULTI_SOURCE_COMBO"]

    lines: list[str] = [
        f"# 시험지 문항별 출처 추적 리포트 — `{exam_name}`",
        "",
        "## 1. 요약",
        f"- **총 분석 문항 수**: {total}문항",
        f"- **인덱스 코퍼스 교재 수**: {n_books}종",
        f"- **출처 특정 문항**: {matched_cnt}문항 ({(matched_cnt / max(1, total)) * 100:.1f}%)",
        f"  - 단일 출처 (`SINGLE_SOURCE`): {verdict_counts['SINGLE_SOURCE']}문항",
        f"  - 조합 변형 (`MULTI_SOURCE_COMBO`): {verdict_counts['MULTI_SOURCE_COMBO']}문항",
        f"  - 보편 유형 (`UNIVERSAL_TYPE`): {verdict_counts['UNIVERSAL_TYPE']}문항",
        f"  - 자체 출제 / DB 외 (`ORIGINAL_OR_UNKNOWN`): {verdict_counts['ORIGINAL_OR_UNKNOWN']}문항",
    ]
    if bayes_info.get("total_anchors"):
        lines.append(
            f"- **시험지 베이즈 앵커**: {bayes_info['total_anchors']}문항 ({bayes_info.get('anchor_books', {})})"
        )
    lines.append("")

    if book_summary:
        lines.append("### 출처 교재별 비중")
        lines.append("| 교재 (`doc_id`) | 매칭 문항 수 | 전체 시험지 대비 | 특정 문항 대비 |")
        lines.append("|---|---:|---:|---:|")
        for b in book_summary:
            lines.append(
                f"| {b['doc_id']} | {b['count']} | {b['pct_of_exam']:.1f}% | {b['pct_of_matched']:.1f}% |"
            )
        lines.append("")

    lines.append("## 2. 문항별 요약표")
    lines.append("| 문항 | 판정 | 종합 | 표면 | 논리 | IBF | 단원 | 매칭 출처 | 변형 연산자 |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|")
    for it in items_view:
        verdict = it.get("verdict") or "-"
        raw_srcs = " + ".join(f"{s['doc_id']}:{s['item_key']}" for s in it.get("primary_sources", []))
        if raw_srcs and verdict in ("ORIGINAL_OR_UNKNOWN", "UNIVERSAL_TYPE"):
            srcs = f"(참고) {raw_srcs}"
        else:
            srcs = raw_srcs or "-"
        diff = it.get("transformation_diff") or {}
        ops = ", ".join(diff.get("operators", [])) if diff else "-"
        lines.append(
            f"| `{it['item_key']}` | {VERDICT_KO.get(verdict, verdict)} "
            f"| {it.get('confidence', 0.0):.3f} | {it.get('surface_inheritance', 0.0):.3f} "
            f"| {it.get('logic_preservation', 0.0):.3f} | {it.get('avg_ibf', 0.0):.2f} "
            f"| {it.get('domain') or '-'} | {srcs} | {ops} |"
        )
    lines.append("")

    lines.append("## 3. 문항별 상세 대조")
    for it in items_view:
        verdict = it.get("verdict") or "-"
        lines.append(f"### {it['item_key']} — {VERDICT_KO.get(verdict, verdict)} (`{verdict}`)")
        lines.append(
            f"- **페이지**: p.{', '.join(str(p) for p in it.get('pages', [])) or '-'} "
            f"| **단원**: {it.get('domain') or '-'} "
            f"| **종합**: {it.get('confidence', 0.0):.3f} "
            f"(표면 {it.get('surface_inheritance', 0.0):.3f} / 논리 {it.get('logic_preservation', 0.0):.3f}, IBF {it.get('avg_ibf', 0.0):.2f})"
        )
        lines.append("")
        lines.append("**[시험지 문항]**")
        lines.append("")
        lines.append(it.get("problem_text") or "(본문 없음)")
        if it.get("choices"):
            lines.append("")
            lines.append(" / ".join(it["choices"]))
        lines.append("")

        src_details = it.get("source_details") or []
        if src_details:
            for s_idx, sd in enumerate(src_details, start=1):
                lines.append(
                    f"**[매칭 원본 {s_idx}: `{sd['doc_id']}` · `{sd['item_key']}`]** "
                    f"(최종 {sd.get('final_score', 0.0):.3f}, 표면 {sd.get('surface_score', 0.0):.3f}, 논리 {sd.get('logic_score', 0.0):.3f})"
                )
                lines.append("")
                lines.append(sd.get("problem_text") or "(원본 문항 텍스트 없음)")
                lines.append("")

        diff = it.get("transformation_diff")
        if diff:
            lines.append("**[변형 분석 (LLM Diff)]**")
            lines.append(f"- 연산자: {', '.join(diff.get('operators', [])) or '-'}")
            lines.append(f"- 표면 변화: {diff.get('surface_changes', '-')}")
            lines.append(f"- 논리 변화: {diff.get('logic_changes', '-')}")
            lines.append(f"- 요약: {diff.get('summary', '-')}")
            lines.append("")

        top_cands = it.get("top_candidates") or []
        if top_cands:
            lines.append("**[상위 후보]**")
            for rank, c in enumerate(top_cands, start=1):
                lines.append(
                    f"{rank}. `{c['doc_id']}` · `{c['item_key']}` — "
                    f"최종 {c['final_score']:.3f} (표면 {c['surface_score']:.3f}, 논리 {c['logic_score']:.3f}, IBF {c['avg_ibf']:.2f})"
                )
            lines.append("")

    return "\n".join(lines).strip() + "\n"


class NotableItem(BaseModel):
    item_key: str = Field(..., description="주목할 시험지 문항 ID")
    tag: str = Field(..., description="핵심 라벨 (예: '고난도 변형', '조합 출제', '자체 킬러', '핵심 대표')")
    comment: str = Field(..., description="이 문항이 왜 중요한지 1~2문장 분석")


class ChartTakeaways(BaseModel):
    verdict: str = Field("", description="판정 유형 분포 차트 아래 1줄 핵심 인사이트")
    domain: str = Field("", description="단원별 출제 차트 아래 1줄 핵심 인사이트")
    scatter: str = Field("", description="표면 vs 논리 산점도 아래 1줄 핵심 인사이트")
    operators: str = Field("", description="변형 방식 빈도 차트 아래 1줄 핵심 인사이트")


class ExamExecutiveReport(BaseModel):
    headline: str = Field(..., description="시험지 전체 성격을 압축한 1문장 헤드라인")
    overall_assessment: str = Field(..., description="전체 출제 경향, 난이도 구조, 변별력 형성 방식 총평 (3~5문장)")
    textbook_dependency_analysis: str = Field(..., description="부교재 의존도 및 출처 활용 패턴 분석 (2~4문장)")
    transformation_style_analysis: str = Field(..., description="표면 계승 vs 논리 보존 관점의 출제자 변형 성향 분석 (2~4문장)")
    domain_balance_analysis: str = Field(..., description="단원별 출제 편중 및 핵심 단원 분석 (2~4문장)")
    notable_items: list[NotableItem] = Field(default_factory=list, description="주목해야 할 핵심 문항 3~5개")
    study_strategy: list[str] = Field(default_factory=list, description="다음 시험 대비 구체적 내신 학습 전략 3~5개")
    chart_takeaways: ChartTakeaways = Field(default_factory=ChartTakeaways)


EXEC_REPORT_SYSTEM_PROMPT = """당신은 한국 고등학교 수학 내신 기출 분석 전문가입니다.
시험지 전체의 문항별 출처 추적 데이터(판정 결과, 출처 교재, 표면 계승도, 논리 보존도, 변형 연산자, 단원 분포)를 종합하여
학부모·학생·강사가 한눈에 출제 경향을 파악할 수 있는 간결하고 날카로운 시험지 총평 리포트를 작성하세요.

[작성 규칙]
1. 제공된 통계 수치와 문항 번호에 철저히 근거하여 작성하고, 없는 사실이나 문항을 지어내지 마세요.
2. 문체는 명확하고 간결한 한국어 리포트 문체('~함', '~이다' 또는 '~합니다' 일관 유지)로 작성하세요.
3. 수학 기호가 필요한 경우 인라인 LaTeX($...$)을 사용하며, JSON 문자열 내 백슬래시는 반드시 이중 이스케이프(\\\\)하세요.
4. notable_items에는 실제 입력에 존재하는 item_key만 3~5개 선정하세요.
5. 출력은 반드시 지정된 JSON 스키마의 순수 JSON 객체 하나만 반환하세요."""


def build_fallback_executive_report(
    exam_name: str,
    book_summary: list[dict[str, Any]],
    items_view: list[dict[str, Any]],
) -> ExamExecutiveReport:
    """LLM 호출 실패 또는 --no-executive-report 시 통계 기반 한국어 총평 자동 생성."""
    total = len(items_view)
    verdict_counts = Counter(it.get("verdict") or "ORIGINAL_OR_UNKNOWN" for it in items_view)
    single_cnt = verdict_counts["SINGLE_SOURCE"]
    combo_cnt = verdict_counts["MULTI_SOURCE_COMBO"]
    univ_cnt = verdict_counts["UNIVERSAL_TYPE"]
    orig_cnt = verdict_counts["ORIGINAL_OR_UNKNOWN"]
    matched = single_cnt + combo_cnt
    rate = round((matched / max(1, total)) * 100)

    matched_items = [it for it in items_view if it.get("verdict") in ("SINGLE_SOURCE", "MULTI_SOURCE_COMBO")]
    avg_surface = round(
        (sum(float(it.get("surface_inheritance") or 0.0) for it in matched_items) / max(1, len(matched_items))) * 100
    ) if matched_items else 0
    avg_logic = round(
        (sum(float(it.get("logic_preservation") or 0.0) for it in matched_items) / max(1, len(matched_items))) * 100
    ) if matched_items else 0

    domain_counts = Counter(
        (it.get("domain") or "미분류").split("_", 1)[-1]
        for it in items_view
        if it.get("domain")
    )
    top_domains = domain_counts.most_common(3)
    op_counts = Counter(
        op.replace("_", " ")
        for it in items_view
        for op in ((it.get("transformation_diff") or {}).get("operators") or [])
    )
    top_ops = op_counts.most_common(3)

    if book_summary:
        top_book = book_summary[0]
        headline = f"{top_book['doc_id']} 중심의 출제 구조 — 전체 {total}문항 중 {rate}%({matched}문항)가 부교재 연계"
    elif matched > 0:
        headline = f"전체 {total}문항 중 {rate}%({matched}문항)가 등록 부교재와 연계된 시험지"
    else:
        headline = f"자체 출제·신규 유형 비중이 높은 시험지 (전체 {total}문항 분석)"

    overall = (
        f"'{exam_name}' 시험지의 총 {total}문항을 분석한 결과, 단일 출처 {single_cnt}문항과 다중 출처 조합 {combo_cnt}문항을 합쳐 "
        f"전체 문항의 {rate}%({matched}문항)가 부교재 코퍼스와 직접 연계된 것으로 확인되었습니다. "
        f"보편 유형은 {univ_cnt}문항, 자체 출제 또는 DB 외 문항은 {orig_cnt}문항으로 분류되었습니다."
    )

    if book_summary:
        book_parts = ", ".join(f"{b['doc_id']}({b['count']}문항, {b['pct_of_exam']}%)" for b in book_summary[:3])
        dep_text = f"출처가 특정된 문항은 {book_parts} 순으로 분포하며, 주요 부교재의 핵심 문항을 시험의 뼈대로 적극 활용하는 출제 성향을 보입니다."
    else:
        dep_text = "현재 등록된 부교재 인덱스에서 직접 일치하는 문항 비중이 낮아, 다른 부교재나 교사 자체 제작 문항 비중이 높은 것으로 판단됩니다."

    if matched_items:
        gap = avg_logic - avg_surface
        if gap >= 8:
            style_desc = "표면 조건이나 표현을 바꿔 낯설게 만들되 핵심 풀이 발상은 유지하는 '발상 차용형 변형' 성향이 두드러집니다."
        elif avg_surface >= 75 and avg_logic >= 75:
            style_desc = "원본 문항의 조건 구조와 풀이 흐름을 모두 높게 유지하는 '수치·계수 중심 변형' 비중이 높습니다."
        else:
            style_desc = "표면 표현과 풀이 전개를 균형 있게 변형하여 체감 난이도를 조절하는 패턴을 보입니다."
        op_note = (
            f" 특히 '{top_ops[0][0]}'({top_ops[0][1]}회) 변형이 가장 빈번하게 관찰되었습니다."
            if top_ops
            else ""
        )
        trans_text = f"연계 문항의 평균 표면 계승도는 {avg_surface}%, 평균 논리 보존도는 {avg_logic}%입니다. {style_desc}{op_note}"
    else:
        trans_text = "출처 특정 문항이 부족하여 변형 패턴 통계는 제한적입니다. 추가 부교재를 인덱싱하면 변형 성향을 더 정밀하게 파악할 수 있습니다."

    if top_domains:
        dom_str = ", ".join(f"{d}({c}문항)" for d, c in top_domains)
        dom_text = f"출제 비중이 높은 핵심 단원은 {dom_str} 순으로 나타났습니다. 상위 단원에 출제 문항이 집중되어 있어 해당 단원의 변형 대응력이 등급을 좌우합니다."
    else:
        dom_text = "단원 메타데이터가 충분하지 않아 단원 편중 분석이 제한됩니다."

    notable: list[NotableItem] = []
    # Pick combo / high logic-surface gap / high confidence / original items
    for it in items_view:
        if len(notable) >= 4:
            break
        v = it.get("verdict")
        s = float(it.get("surface_inheritance") or 0.0)
        l = float(it.get("logic_preservation") or 0.0)
        diff_sum = (it.get("transformation_diff") or {}).get("summary") or ""
        if v == "MULTI_SOURCE_COMBO":
            notable.append(NotableItem(
                item_key=it["item_key"],
                tag="조합 변형",
                comment=diff_sum or f"복수 원본의 핵심 추론 단계를 결합한 복합 문항(논리 보존 {round(l * 100)}%).",
            ))
        elif v == "SINGLE_SOURCE" and (l - s) >= 0.12:
            notable.append(NotableItem(
                item_key=it["item_key"],
                tag="발상 차용 변형",
                comment=diff_sum or f"표면 계승도({round(s * 100)}%) 대비 논리 보존도({round(l * 100)}%)가 높아 외형만 바꾼 변별 문항.",
            ))
    if len(notable) < 3:
        for it in sorted(matched_items, key=lambda x: float(x.get("confidence") or 0.0), reverse=True):
            if len(notable) >= 4 or any(n.item_key == it["item_key"] for n in notable):
                continue
            srcs = it.get("primary_sources") or []
            src_str = f"{srcs[0]['doc_id']} {srcs[0]['item_key']}" if srcs else "부교재"
            diff_sum = (it.get("transformation_diff") or {}).get("summary") or f"{src_str} 문항과 높은 유사도({round(float(it.get('confidence') or 0) * 100)}%)를 보임."
            notable.append(NotableItem(item_key=it["item_key"], tag="핵심 연계", comment=diff_sum))
    if len(notable) < 4:
        for it in items_view:
            if len(notable) >= 4:
                break
            if it.get("verdict") == "ORIGINAL_OR_UNKNOWN" and not any(n.item_key == it["item_key"] for n in notable):
                notable.append(NotableItem(
                    item_key=it["item_key"],
                    tag="자체 출제",
                    comment=f"{it.get('domain') or '핵심'} 영역의 신규·자체 출제 문항으로 낯선 조건 해석 훈련이 필요함.",
                ))

    strategies = [
        f"최다 연계 교재({book_summary[0]['doc_id']})의 핵심 유형은 단순 답 암기가 아니라 중간 추론 단계(Lemma) 단위로 완벽히 체화하세요."
        if book_summary
        else "학교 지정 부교재 및 프린트의 핵심 유형을 풀이 단계 중심으로 정리하세요.",
        f"상위 출제 단원({', '.join(d for d, _ in top_domains[:2])})의 고난도·조건 변형 문항을 집중 반복하세요."
        if top_domains
        else "단원별 핵심 개념과 경계 조건 함정을 중심으로 오답 노트를 구성하세요.",
        f"빈출 변형 패턴('{top_ops[0][0]}')에 대비해 계수·조건을 바꾼 유사 변형 문항을 시간 내에 푸는 연습이 효과적입니다."
        if top_ops
        else "수치·입출력 조건이 바뀐 변형 문항에서 동일한 핵심 발상을 빠르게 떠올리는 훈련이 필요합니다.",
    ]

    takeaways = ChartTakeaways(
        verdict=f"전체 {total}문항 중 {rate}%({matched}문항)가 부교재 출처로 특정됨",
        domain=f"{top_domains[0][0]} 단원이 {top_domains[0][1]}문항으로 최다 출제" if top_domains else "단원 분포 집계 완료",
        scatter=f"연계 문항 평균 표면 계승 {avg_surface}% · 논리 보존 {avg_logic}%",
        operators=f"'{top_ops[0][0]}' 변형이 {top_ops[0][1]}회로 가장 빈번함" if top_ops else "문항별 종합 매칭 점수 상위 분포",
    )

    return ExamExecutiveReport(
        headline=headline,
        overall_assessment=overall,
        textbook_dependency_analysis=dep_text,
        transformation_style_analysis=trans_text,
        domain_balance_analysis=dom_text,
        notable_items=notable,
        study_strategy=strategies,
        chart_takeaways=takeaways,
    )


async def generate_exam_executive_report(
    client: Optional[AsyncOpenAI],
    model: str,
    exam_name: str,
    book_summary: list[dict[str, Any]],
    items_view: list[dict[str, Any]],
    use_json_object: bool = True,
) -> ExamExecutiveReport:
    fallback = build_fallback_executive_report(exam_name, book_summary, items_view)
    if client is None or not items_view:
        return fallback

    compact_items = []
    for it in items_view:
        srcs = [f"{s['doc_id']}:{s['item_key']}" for s in (it.get("primary_sources") or [])]
        diff = it.get("transformation_diff") or {}
        compact_items.append(
            {
                "item_key": it["item_key"],
                "domain": it.get("domain"),
                "verdict": it.get("verdict"),
                "confidence": it.get("confidence"),
                "surface": it.get("surface_inheritance"),
                "logic": it.get("logic_preservation"),
                "sources": srcs,
                "operators": diff.get("operators", []),
                "diff_summary": diff.get("summary", ""),
            }
        )

    schema_hint = json.dumps(ExamExecutiveReport.model_json_schema(), ensure_ascii=False)
    user_prompt = (
        f"[시험지명] {exam_name}\n"
        f"[총 문항 수] {len(items_view)}\n"
        f"[출처 교재별 요약]\n{json.dumps(book_summary, ensure_ascii=False)}\n\n"
        f"[문항별 추적 결과 요약]\n{json.dumps(compact_items, ensure_ascii=False)}\n\n"
        f"위 분석 데이터를 바탕으로 시험지 전체 총평 리포트를 아래 JSON 스키마에 맞춰 작성하세요.\n\n"
        f"Schema:\n{schema_hint}"
    )

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": EXEC_REPORT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        resp = await client.chat.completions.create(**kwargs)
        raw = resp.choices[0].message.content or "{}"
        parsed = ExamExecutiveReport.model_validate(matcher.parse_json_resilient(raw))
        # Ensure notable_items only reference valid keys
        valid_keys = {it["item_key"] for it in items_view}
        parsed.notable_items = [n for n in parsed.notable_items if n.item_key in valid_keys][:5]
        if not parsed.notable_items:
            parsed.notable_items = fallback.notable_items
        return parsed
    except Exception as exc:
        print(f"[Executive Report] LLM 총평 생성 실패, 통계 기반 리포트로 대체합니다: {exc}", file=sys.stderr)
        return fallback


def build_executive_markdown_report(
    exam_name: str,
    book_summary: list[dict[str, Any]],
    items_view: list[dict[str, Any]],
    exec_report: ExamExecutiveReport,
) -> str:
    total = len(items_view)
    verdict_counts = Counter(it.get("verdict") or "ORIGINAL_OR_UNKNOWN" for it in items_view)
    matched = verdict_counts["SINGLE_SOURCE"] + verdict_counts["MULTI_SOURCE_COMBO"]
    rate = round((matched / max(1, total)) * 100, 1)

    lines: list[str] = [
        f"# 시험지 전체 총평 리포트 — `{exam_name}`",
        "",
        f"> **{exec_report.headline}**",
        "",
        "## 1. 핵심 지표",
        f"- **총 문항 수**: {total}문항",
        f"- **부교재 출처 일치율**: {rate}% ({matched}/{total}문항)",
        f"  - 단일 출처: {verdict_counts['SINGLE_SOURCE']}문항 / 조합 변형: {verdict_counts['MULTI_SOURCE_COMBO']}문항 / 보편 유형: {verdict_counts['UNIVERSAL_TYPE']}문항 / 자체 출제: {verdict_counts['ORIGINAL_OR_UNKNOWN']}문항",
        "",
    ]
    if book_summary:
        lines.append("### 출처 교재별 비중")
        lines.append("| 교재 | 문항 수 | 전체 대비 |")
        lines.append("|---|---:|---:|")
        for b in book_summary:
            lines.append(f"| {b['doc_id']} | {b['count']}문항 | {b['pct_of_exam']:.1f}% |")
        lines.append("")

    lines.extend([
        "## 2. 출제 총평",
        exec_report.overall_assessment,
        "",
        "## 3. 부교재 활용 및 출처 의존도",
        exec_report.textbook_dependency_analysis,
        "",
        "## 4. 변형 패턴 분석",
        exec_report.transformation_style_analysis,
        "",
        "## 5. 단원 구성 및 변별 포인트",
        exec_report.domain_balance_analysis,
        "",
    ])

    if exec_report.notable_items:
        lines.append("## 6. 주목해야 할 핵심 문항")
        for n in exec_report.notable_items:
            lines.append(f"- **`{n.item_key}` [{n.tag}]**: {n.comment}")
        lines.append("")

    if exec_report.study_strategy:
        lines.append("## 7. 내신 대비 전략")
        for idx, st in enumerate(exec_report.study_strategy, start=1):
            lines.append(f"{idx}. {st}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def scan_report_history(out_dir: Path) -> list[dict[str, Any]]:
    if not out_dir.exists():
        return []
    files = sorted(out_dir.glob("*.report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    history: list[dict[str, Any]] = []
    for fp in files[:30]:
        stem = fp.name[: -len(".report.json")]
        exam_name = stem + ".pdf"
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            exam_name = (data.get("config") or {}).get("exam_name") or exam_name
        except Exception:
            pass
        history.append({"id": stem, "exam_name": exam_name})
    return history


# =============================================================================
# 3. 실행 컨텍스트 & 단일 시험지 분석 잡
# =============================================================================

@dataclass
class TracerContext:
    args: argparse.Namespace
    loaded_env: Optional[Path]
    out_dir: Path
    store: matcher.LocalVectorStore | matcher.PgVectorStore
    monitor: ExamTracerMonitor
    ocr_model: str
    solve_model: str
    ir_model: str
    embed_model: str
    diff_model: str
    report_model: str
    study_model: str
    auto_solve: bool
    default_with_diff: bool
    default_exec_report: bool
    use_json_object: bool
    dpi: int
    concurrency: int
    batch_size: int
    max_batch_chars: int
    max_text_chars: int
    ocr_api_key: Optional[str]
    ocr_base_url: Optional[str]
    solve_api_key: Optional[str]
    solve_base_url: Optional[str]
    ir_api_key: Optional[str]
    ir_base_url: Optional[str]
    embed_api_key: Optional[str]
    embed_base_url: Optional[str]
    diff_api_key: Optional[str]
    diff_base_url: Optional[str]


def _make_clients(
    ctx: TracerContext,
    *,
    skip_ir_all: bool,
    skip_ocr: bool,
    with_diff: bool,
) -> tuple[
    Optional[AsyncOpenAI],
    Optional[AsyncOpenAI],
    Optional[AsyncOpenAI],
    AsyncOpenAI,
    Optional[AsyncOpenAI],
]:
    if not skip_ir_all and not skip_ocr and not ctx.ocr_api_key:
        raise ValueError("OCR API 키가 필요합니다 (--api-key 또는 OCR_API_KEY / OPENAI_API_KEY).")
    if not skip_ir_all and not ctx.ir_api_key:
        raise ValueError("IR API 키가 필요합니다 (--api-key 또는 IR_API_KEY / OPENAI_API_KEY).")
    if not ctx.embed_api_key:
        raise ValueError("임베딩 API 키가 필요합니다 (--api-key 또는 EMBED_API_KEY / OPENAI_API_KEY).")
    if with_diff and not ctx.diff_api_key:
        raise ValueError("Diff 생성 API 키가 필요합니다 (--api-key 또는 DIFF_API_KEY / OPENAI_API_KEY).")

    cache: dict[tuple[Optional[str], Optional[str]], AsyncOpenAI] = {}

    def _get(key: Optional[str], url: Optional[str]) -> AsyncOpenAI:
        assert key is not None
        ck = (key, url)
        if ck not in cache:
            cache[ck] = AsyncOpenAI(api_key=key, base_url=url)
        return cache[ck]

    embed_client = _get(ctx.embed_api_key, ctx.embed_base_url)
    diff_client = _get(ctx.diff_api_key, ctx.diff_base_url) if with_diff else None
    ocr_client = _get(ctx.ocr_api_key, ctx.ocr_base_url) if (not skip_ir_all and not skip_ocr) else None
    solve_client = _get(ctx.solve_api_key, ctx.solve_base_url) if (not skip_ir_all and ctx.auto_solve) else None
    ir_client = _get(ctx.ir_api_key, ctx.ir_base_url) if not skip_ir_all else None
    return ocr_client, solve_client, ir_client, embed_client, diff_client


async def execute_exam_trace_job(
    ctx: TracerContext,
    input_path: Path,
    *,
    with_diff: Optional[bool] = None,
    resume: Optional[bool] = None,
    pages: Optional[str] = None,
    skip_ocr: bool = False,
    skip_ir: bool = False,
) -> None:
    input_path = input_path.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {input_path}")

    eff_with_diff = ctx.default_with_diff if with_diff is None else with_diff
    eff_resume = ctx.args.resume if resume is None else resume
    eff_pages = ctx.args.pages if pages is None else pages

    input_is_ir3 = input_path.suffix.lower() == ".jsonl"
    if input_is_ir3:
        stem = input_path.name[: -len(".ir3.jsonl")] if input_path.name.endswith(".ir3.jsonl") else input_path.stem
    else:
        stem = input_path.stem

    skip_ir_all = input_is_ir3 or skip_ir

    ocr_jsonl_path = ctx.out_dir / f"{stem}.ocr.jsonl"
    solved_jsonl_path = ctx.out_dir / f"{stem}.solved.jsonl"
    ir_jsonl_path = input_path if input_is_ir3 else (ctx.out_dir / f"{stem}.ir3.jsonl")
    matches_jsonl_path = ctx.out_dir / f"{stem}.matches.jsonl"
    report_md_path = ctx.out_dir / f"{stem}.report.md"
    report_html_path = ctx.out_dir / f"{stem}.report.html"
    executive_md_path = ctx.out_dir / f"{stem}.executive_report.md"
    executive_html_path = ctx.out_dir / f"{stem}.executive_report.html"
    report_json_path = ctx.out_dir / f"{stem}.report.json"

    monitor = ctx.monitor
    monitor.reset_for_run(
        config={
            "exam_name": input_path.name,
            "exam_path": str(input_path),
            "backend": ctx.args.backend,
            "n_books": ctx.store.n_books,
            "ocr_model": ctx.ocr_model,
            "solve_model": ctx.solve_model,
            "ir_model": ctx.ir_model,
            "embed_model": ctx.embed_model,
            "diff_model": ctx.diff_model,
            "with_diff": eff_with_diff,
            "dpi": ctx.dpi,
            "concurrency": ctx.concurrency,
        },
        outputs={
            "ocr_jsonl": None if skip_ir_all else str(ocr_jsonl_path),
            "solved_jsonl": None if (skip_ir_all or not ctx.auto_solve) else str(solved_jsonl_path),
            "ir_jsonl": str(ir_jsonl_path),
            "matches_jsonl": str(matches_jsonl_path),
            "report_md": str(report_md_path),
            "report_html": str(report_html_path),
            "executive_md": str(executive_md_path),
            "executive_html": str(executive_html_path),
        },
    )

    adapter = _StageMonitorAdapter(monitor)
    if ctx.loaded_env:
        monitor.log(f".env 로드됨: {ctx.loaded_env}", phase="system")

    cfg = matcher.ScorerConfig(
        residual_tau=ctx.args.residual_tau,
        combo_lambda=ctx.args.combo_lambda,
        unknown_score_thresh=ctx.args.unknown_thresh,
        bayes_alpha=ctx.args.bayes_alpha,
        min_books_for_ibf=ctx.args.min_books_for_ibf,
    )

    try:
        ocr_client, solve_client, ir_client, embed_client, diff_client = _make_clients(
            ctx,
            skip_ir_all=skip_ir_all,
            skip_ocr=skip_ocr,
            with_diff=eff_with_diff,
        )

        # ------------------------------------------------------------------
        # Phase 1~4: PDF -> OCR -> Merge/Solve -> 3-Layer IR
        # ------------------------------------------------------------------
        if skip_ir_all:
            if not ir_jsonl_path.exists():
                raise FileNotFoundError(f"--skip-ir 지정 시 기존 IR 파일이 필요합니다: {ir_jsonl_path}")
            query_records = matcher.load_jsonl(ir_jsonl_path)
            if not query_records:
                raise ValueError(f"IR JSONL이 비어 있습니다: {ir_jsonl_path}")
            monitor.skip_phase("render", message="기존 IR3 입력으로 생략됨")
            monitor.skip_phase("ocr", message="기존 IR3 입력으로 생략됨")
            monitor.skip_phase("solve", message="기존 IR3 입력으로 생략됨")
            monitor.skip_phase("ir3", message=f"기존 IR3 {len(query_records)}문항 로드됨")
            monitor.mark_output_saved("ir")
            monitor.register_items(
                [
                    {
                        "item_key": r["item_key"],
                        "section": r.get("section"),
                        "problem_number": r.get("problem_number"),
                        "pages": r.get("pages", []),
                        "problem_text": r.get("problem_text", ""),
                        "choices": r.get("choices", []),
                        "answer": r.get("answer"),
                        "solution_text": r.get("solution_text", ""),
                        "solution_generated": bool(r.get("solution_generated", False)),
                        "figure_description": r.get("figure_description"),
                        "domain": r.get("ir", {}).get("layer1_slots", {}).get("domain"),
                        "canonical_summary": r.get("ir", {}).get("layer1_slots", {}).get("canonical_problem_summary"),
                    }
                    for r in query_records
                ]
            )
            for r in query_records:
                monitor.update_item(r["item_key"], stage="ir_done")
            print(f"[IR3] 기존 IR 로드 완료: {ir_jsonl_path} ({len(query_records)}문항)")
        else:
            if skip_ocr:
                if not ocr_jsonl_path.exists():
                    raise FileNotFoundError(f"--skip-ocr 지정 시 기존 OCR 파일이 필요합니다: {ocr_jsonl_path}")
                ocr_pages = [ir_pipe.PageOCRResult.model_validate(row) for row in ir_pipe.load_jsonl(ocr_jsonl_path)]
                monitor.skip_phase("render", message="--skip-ocr 지정으로 생략됨")
                monitor.skip_phase("ocr", message=f"기존 OCR {len(ocr_pages)}페이지 로드됨")
                monitor.init_ocr_pages(
                    [r.page_num for r in ocr_pages],
                    {
                        r.page_num: {
                            "page_type": r.page_type,
                            "items_count": len(r.items),
                            "item_keys": [it.item_key for it in r.items],
                        }
                        for r in ocr_pages
                    },
                )
                monitor.mark_output_saved("ocr")
                print(f"[OCR] 생략됨. 기존 OCR 로드: {ocr_jsonl_path} ({len(ocr_pages)} pages)")
            else:
                assert ocr_client is not None
                ocr_pages = await ir_pipe.run_stage1_ocr(
                    client=ocr_client,
                    pdf_path=input_path,
                    ocr_jsonl_path=ocr_jsonl_path,
                    model=ctx.ocr_model,
                    dpi=ctx.dpi,
                    concurrency=ctx.concurrency,
                    page_range=ir_pipe.parse_page_range(eff_pages),
                    resume=eff_resume,
                    use_json_object=ctx.use_json_object,
                    monitor=adapter,  # type: ignore[arg-type]
                )

            merged_items = ir_pipe.merge_ocr_pages_to_items(ocr_pages, input_path)
            merge_msg = f"[Merge] {len(ocr_pages)}페이지 -> {len(merged_items)}개 시험지 문항 추출."
            print(merge_msg)
            monitor.log(merge_msg, phase="solve")
            if not merged_items:
                raise RuntimeError("시험지 PDF에서 추출된 문항이 없습니다. OCR 결과를 확인하세요.")

            monitor.register_items(
                [
                    {
                        "item_key": it.item_key,
                        "section": it.section,
                        "problem_number": it.problem_number,
                        "pages": it.pages,
                        "problem_text": it.problem_text,
                        "choices": it.choices,
                        "answer": it.answer,
                        "solution_text": it.solution_text,
                        "solution_generated": it.solution_generated,
                        "figure_description": it.figure_description,
                    }
                    for it in merged_items
                ]
            )

            if ctx.auto_solve:
                assert solve_client is not None
                await ir_pipe.run_missing_solution_generation(
                    client=solve_client,
                    merged_items=merged_items,
                    solved_jsonl_path=solved_jsonl_path,
                    model=ctx.solve_model,
                    concurrency=ctx.concurrency,
                    resume=eff_resume,
                    use_json_object=ctx.use_json_object,
                    monitor=adapter,  # type: ignore[arg-type]
                )
            else:
                monitor.skip_phase("solve", message="--no-solve 지정으로 생략됨")

            assert ir_client is not None
            ir_records = await ir_pipe.run_stage2_ir(
                client=ir_client,
                merged_items=merged_items,
                ir_jsonl_path=ir_jsonl_path,
                model=ctx.ir_model,
                concurrency=ctx.concurrency,
                resume=eff_resume,
                include_notes=False,
                use_json_object=ctx.use_json_object,
                monitor=adapter,  # type: ignore[arg-type]
            )
            query_records = [r.model_dump() for r in ir_records]

        # ------------------------------------------------------------------
        # Phase 5: 출처 매칭 (배치 임베딩 + Pass 1 앵커 + Pass 2 베이즈/조합)
        # ------------------------------------------------------------------
        monitor.start_phase("match", total=len(query_records), message="시험지 문항 임베딩 생성 중...")
        monitor.log(f"[Match] 시험지 {len(query_records)}문항 임베딩 및 출처 매칭 시작 (model={ctx.embed_model})", phase="match")

        l1_texts = [matcher.build_layer1_text(r) for r in query_records]
        l3_texts = [matcher.build_layer3_text(r) for r in query_records]
        q_step_texts: list[str] = []
        q_step_slices: list[tuple[int, int]] = []
        for r in query_records:
            s_start = len(q_step_texts)
            for st in r["ir"]["layer2_dag"].get("steps", []):
                q_step_texts.append(matcher.build_step_text(st))
            q_step_slices.append((s_start, len(q_step_texts)))

        q_l1_vecs, q_l3_vecs, q_all_step_vecs = await asyncio.gather(
            matcher.embed_texts_batch(
                embed_client,
                l1_texts,
                ctx.embed_model,
                batch_size=ctx.batch_size,
                concurrency=ctx.concurrency,
                max_batch_chars=ctx.max_batch_chars,
                max_text_chars=ctx.max_text_chars,
                on_retry=lambda m: monitor.log(m, level="warn", phase="match"),
            ),
            matcher.embed_texts_batch(
                embed_client,
                l3_texts,
                ctx.embed_model,
                batch_size=ctx.batch_size,
                concurrency=ctx.concurrency,
                max_batch_chars=ctx.max_batch_chars,
                max_text_chars=ctx.max_text_chars,
                on_retry=lambda m: monitor.log(m, level="warn", phase="match"),
            ),
            matcher.embed_texts_batch(
                embed_client,
                q_step_texts,
                ctx.embed_model,
                batch_size=ctx.batch_size,
                concurrency=ctx.concurrency,
                max_batch_chars=ctx.max_batch_chars,
                max_text_chars=ctx.max_text_chars,
                on_retry=lambda m: monitor.log(m, level="warn", phase="match"),
            ),
        )

        monitor.update_phase("match", message="후보 검색 및 시험지 패턴 분석 중...")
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
            q_tokens = matcher.extract_sparse_fingerprints(rec)

            cands = ctx.store.retrieve_candidates(q_l1_vecs[idx], q_l3_vecs[idx], q_svecs, top_k=ctx.args.top_k)
            cand_pool = {(c.doc_id, c.item_key): c for c in cands}

            scored_list: list[tuple[matcher.SourceCandidate, list[matcher.StepMatchDetail]]] = []
            for c in cands:
                sc, aligns = matcher.score_single_candidate(
                    q_l1_vec=q_l1_vecs[idx],
                    q_l3_vec=q_l3_vecs[idx],
                    q_tokens=q_tokens,
                    q_steps=q_steps,
                    q_step_vecs=q_svecs,
                    cand=c,
                    token_df_books=ctx.store.token_df_books,
                    n_books=ctx.store.n_books,
                    cfg=cfg,
                )
                scored_list.append((sc, aligns))

            scored_list.sort(key=lambda x: x[0].raw_combined_score, reverse=True)
            ranked_scs = [x[0] for x in scored_list]
            margin_raw, _ = matcher.compute_cross_book_margin(ranked_scs)

            is_anchor = False
            if ranked_scs:
                top1 = ranked_scs[0]
                is_anchor = (
                    top1.raw_combined_score >= 0.72
                    and top1.avg_ibf >= cfg.universal_ibf_thresh
                    and (margin_raw >= 0.05 or ctx.store.n_books < cfg.min_books_for_ibf)
                )
                if is_anchor:
                    anchor_book_counts[top1.doc_id] += 1

            monitor.update_item(rec["item_key"], stage="matching", is_anchor=is_anchor)
            per_item_state.append(
                {
                    "rec": rec,
                    "q_steps": q_steps,
                    "q_svecs": q_svecs,
                    "cand_pool": cand_pool,
                    "scored_list": scored_list,
                }
            )

        total_anchors = sum(anchor_book_counts.values())
        n_books_eff = max(1, ctx.store.n_books)
        book_priors: dict[str, float] = {}
        if total_anchors >= 2 and ctx.store.n_books >= 2:
            denom = total_anchors + n_books_eff * 0.5
            for b, cnt in anchor_book_counts.items():
                book_priors[b] = (cnt + 0.5) / denom
            default_prior = 0.5 / denom
        else:
            default_prior = 1.0 / n_books_eff

        bayes_info = {"total_anchors": total_anchors, "anchor_books": dict(anchor_book_counts)}
        monitor.set_bayes_info(bayes_info)

        matcher.reset_jsonl(matches_jsonl_path)
        final_results: list[matcher.MatchResult] = []
        diff_jobs: list[tuple[int, dict[str, Any], list[matcher.CandidateItemData]]] = []

        for idx, st in enumerate(per_item_state):
            rec = st["rec"]
            scored_list = st["scored_list"]
            cand_pool: dict[tuple[str, str], matcher.CandidateItemData] = st["cand_pool"]

            if not scored_list:
                res = matcher.MatchResult(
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
                matcher.append_jsonl(matches_jsonl_path, res.model_dump())
                monitor.update_item(
                    rec["item_key"],
                    stage="done",
                    **res.model_dump(),
                    source_details=[],
                    top_candidates=[],
                )
                monitor.update_phase("match", completed=idx + 1, message=f"{rec['item_key']} 판정 완료")
                continue

            raw_scs = [x[0] for x in scored_list]
            raw_margin, _ = matcher.compute_cross_book_margin(raw_scs)
            is_universal_guard = (
                ctx.store.n_books >= cfg.min_books_for_ibf
                and raw_scs[0].avg_ibf < cfg.universal_ibf_thresh
                and raw_margin < cfg.universal_margin_thresh
            )

            bayesian_applied = False
            if total_anchors >= 2 and ctx.store.n_books >= 2 and not is_universal_guard:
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
            margin_final, runner_ups = matcher.compute_cross_book_margin(ranked_scs)

            primary_cand = cand_pool[(top_sc.doc_id, top_sc.item_key)]
            combo_sources, final_aligns, combo_gain, combo_logic = matcher.run_residual_combo_search(
                store=ctx.store,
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
            combo_eff_score = (
                min(
                    1.0,
                    0.35 * top_sc.surface_score
                    + 0.65 * (combo_logic - cfg.combo_lambda * (len(combo_sources) - 1)),
                )
                if is_combo
                else top_sc.final_score
            )

            verdict = matcher.classify_verdict(
                top_sc=top_sc,
                is_combo=is_combo,
                combo_score=combo_eff_score,
                avg_ibf=top_sc.avg_ibf,
                margin=margin_final,
                n_books=ctx.store.n_books,
                cfg=cfg,
            )

            res = matcher.MatchResult(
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

            src_details = []
            for src in combo_sources:
                c_obj = cand_pool.get((src.doc_id, src.item_key))
                src_details.append(
                    {
                        "doc_id": src.doc_id,
                        "item_key": src.item_key,
                        "section": src.section,
                        "final_score": src.final_score,
                        "surface_score": src.surface_score,
                        "logic_score": src.logic_score,
                        "avg_ibf": src.avg_ibf,
                        "problem_text": c_obj.problem_text if c_obj else "",
                        "solution_text": c_obj.solution_text if c_obj else "",
                    }
                )
            top_cands = [sc.model_dump() for sc in ranked_scs[: max(1, ctx.args.top_candidates)]]

            will_diff = eff_with_diff and verdict in ("SINGLE_SOURCE", "MULTI_SOURCE_COMBO")
            if will_diff:
                src_cand_objs = [
                    cand_pool[(s.doc_id, s.item_key)]
                    for s in combo_sources
                    if (s.doc_id, s.item_key) in cand_pool
                ]
                diff_jobs.append((idx, rec, src_cand_objs))
            else:
                matcher.append_jsonl(matches_jsonl_path, res.model_dump())

            monitor.update_item(
                rec["item_key"],
                stage="matched" if will_diff else "done",
                **res.model_dump(),
                source_details=src_details,
                top_candidates=top_cands,
            )
            monitor.update_phase("match", completed=idx + 1, message=f"{rec['item_key']} 판정 완료")

        monitor.finish_phase("match", message=f"{len(final_results)}문항 출처 매칭 완료")

        # ------------------------------------------------------------------
        # Phase 6: LLM Transformation Diff + 시험지 총평 리포트 + MD/HTML 저장
        # ------------------------------------------------------------------
        total_report_steps = len(diff_jobs) + 3
        monitor.start_phase("report", total=total_report_steps, message="변형 포인트 분석 및 총평 리포트 작성 중...")

        if diff_jobs:
            assert diff_client is not None
            print(f"[Diff] {len(diff_jobs)}문항 변형 연산자 Diff 병렬 생성 중... (model={ctx.diff_model})")
            sem = asyncio.Semaphore(ctx.concurrency)
            diff_done = 0

            async def _run_diff(
                r_idx: int,
                rec: dict[str, Any],
                src_objs: list[matcher.CandidateItemData],
            ) -> None:
                nonlocal diff_done
                monitor.update_item(rec["item_key"], stage="diff_running")
                diff = await matcher.generate_transformation_diff(
                    diff_client,
                    sem,
                    ctx.diff_model,
                    rec,
                    src_objs,
                    use_json_object=ctx.use_json_object,
                )
                final_results[r_idx].transformation_diff = diff
                matcher.append_jsonl(matches_jsonl_path, final_results[r_idx].model_dump())
                diff_done += 1
                monitor.update_item(
                    rec["item_key"],
                    stage="done",
                    transformation_diff=diff.model_dump() if diff else None,
                )
                monitor.update_phase("report", completed=diff_done, message=f"변형 분석 ({diff_done}/{len(diff_jobs)})")

            await asyncio.gather(*[_run_diff(r_idx, rec, src_objs) for r_idx, rec, src_objs in diff_jobs])

        matcher.save_jsonl(matches_jsonl_path, [r.model_dump() for r in final_results])
        monitor.mark_output_saved("matches")

        # 시험지 전체 총평 리포트 생성
        monitor.update_phase("report", completed=len(diff_jobs) + 1, message="시험지 전체 총평 리포트 작성 중...")
        snap = monitor.get_snapshot_dict()
        report_client: Optional[AsyncOpenAI] = None
        if ctx.default_exec_report:
            report_client = diff_client or ir_client
            if report_client is None and ctx.diff_api_key:
                report_client = AsyncOpenAI(api_key=ctx.diff_api_key, base_url=ctx.diff_base_url)

        exec_report = await generate_exam_executive_report(
            client=report_client if ctx.default_exec_report else None,
            model=ctx.report_model,
            exam_name=input_path.name,
            book_summary=snap["book_summary"],
            items_view=snap["items"],
            use_json_object=ctx.use_json_object,
        )
        monitor.set_executive_report(exec_report.model_dump())

        # 총평 리포트 기반 시험 출제 설계 DNA 자동 추출
        snap_with_exec = monitor.get_snapshot_dict()
        exam_dna = await dna_studio.extract_exam_design_dna(
            client=report_client if ctx.default_exec_report else None,
            model=ctx.report_model,
            snapshot=snap_with_exec,
            use_json_object=ctx.use_json_object,
        )
        monitor.set_exam_dna(exam_dna.model_dump())

        # Markdown 리포트 2종 저장 (문항별 상세 + 별도 총평 리포트)
        snap = monitor.get_snapshot_dict()
        md_text = build_markdown_report(
            exam_name=input_path.name,
            n_books=ctx.store.n_books,
            book_summary=snap["book_summary"],
            bayes_info=bayes_info,
            items_view=snap["items"],
        )
        report_md_path.write_text(md_text, encoding="utf-8")
        monitor.mark_output_saved("report_md")

        exec_md_text = build_executive_markdown_report(
            exam_name=input_path.name,
            book_summary=snap["book_summary"],
            items_view=snap["items"],
            exec_report=exec_report,
        )
        executive_md_path.write_text(exec_md_text, encoding="utf-8")
        monitor.mark_output_saved("executive_md")
        monitor.update_phase("report", completed=len(diff_jobs) + 2, message="HTML 리포트 페이지 생성 중...")

        monitor.mark_output_saved("report_html")
        monitor.mark_output_saved("executive_html")
        monitor.update_phase("report", completed=total_report_steps)
        monitor.finish_phase("report", message="총평 & 리포트 저장 완료")
        monitor.finish_pipeline(success=True)

        final_snap = monitor.get_snapshot_dict()
        report_json_path.write_text(json.dumps(final_snap, ensure_ascii=False), encoding="utf-8")
        report_html_path.write_text(
            render_standalone_html_report(final_snap, default_page="items"),
            encoding="utf-8",
        )
        executive_html_path.write_text(
            render_standalone_html_report(final_snap, default_page="report"),
            encoding="utf-8",
        )
        monitor.set_history(scan_report_history(ctx.out_dir))

        # CLI 요약 출력
        print("\n" + "=" * 108)
        print(f"시험지 출처 추적 완료: {input_path.name} (총 {len(final_results)}문항, 코퍼스 교재 {ctx.store.n_books}종)")
        print(f"한 줄 총평: {exec_report.headline}")
        print("=" * 108)
        if final_snap["book_summary"]:
            print("[출처 교재별 비중]")
            for b in final_snap["book_summary"]:
                print(f"  - {b['doc_id']}: {b['count']}문항 (전체 대비 {b['pct_of_exam']:.1f}%)")
            print()

        print(f"{'기출 문항':<14} {'판정':<19} {'종합':>6} {'표면':>6} {'논리':>6} {'IBF':>5}  매칭 출처")
        print("-" * 108)
        for r in final_results:
            raw_srcs = " + ".join(f"{s.doc_id}:{s.item_key}" for s in r.primary_sources)
            if raw_srcs and r.verdict in ("ORIGINAL_OR_UNKNOWN", "UNIVERSAL_TYPE"):
                srcs = f"(참고) {raw_srcs}"
            else:
                srcs = raw_srcs or "-"
            print(
                f"{r.query_item_key:<14} {r.verdict:<19} {r.confidence:>6.3f} "
                f"{r.surface_inheritance:>6.3f} {r.logic_preservation:>6.3f} "
                f"{r.avg_ibf:>5.2f}  {srcs}"
            )
        print("-" * 108)
        print(f"JSONL       : {matches_jsonl_path}")
        print(f"문항별 리포트 : {report_html_path} ({report_md_path})")
        print(f"총평 리포트   : {executive_html_path} ({executive_md_path})")
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        monitor.finish_pipeline(success=False, error=err_msg)
        monitor.log(f"시험지 출처 추적 실패: {err_msg}", level="error", phase="system")
        raise


# =============================================================================
# 4. 앱 부트스트랩 (CLI 단일 실행 + 상시 Web UI 드래그 앤 드롭 서버)
# =============================================================================

async def run_exam_trace(args: argparse.Namespace) -> None:
    loaded_env = load_env_file(args.env_file, script_dir=Path(__file__).resolve().parent)
    if loaded_env:
        print(f"[Env] 로드됨: {loaded_env}")

    out_dir = Path(args.out_dir or env_str("TRACE_OUT_DIR", "OUT_DIR", default="./output/traces") or "./output/traces").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 모델 및 실행 옵션 해석 (.env + CLI)
    ocr_model = args.ocr_model or env_str("OCR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    ir_model = args.ir_model or env_str("IR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    solve_model = args.solve_model or env_str("SOLVE_MODEL", "IR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    diff_model = args.diff_model or env_str("DIFF_MODEL", "IR_MODEL", "OPENAI_MODEL", default="gpt-4o-mini") or "gpt-4o-mini"
    report_model = args.report_model or env_str("REPORT_MODEL", "IR_MODEL", "DIFF_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    study_model = args.study_model or env_str("STUDY_MODEL", "SOLVE_MODEL", "REPORT_MODEL", "IR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"

    auto_solve = (not args.no_solve) and env_bool("AUTO_SOLVE", default=True)
    default_with_diff = (not args.no_diff) and env_bool("WITH_DIFF", default=True)
    default_exec_report = (not args.no_executive_report) and env_bool("EXECUTIVE_REPORT", default=True)
    use_json_object = not (args.no_json_object or env_bool("NO_JSON_OBJECT", default=False))

    dpi = args.dpi if args.dpi is not None else env_int("DPI", "OCR_DPI", default=200)
    concurrency = args.concurrency if args.concurrency is not None else env_int("CONCURRENCY", default=6)
    batch_size = args.batch_size if args.batch_size is not None else env_int("EMBED_BATCH_SIZE", "BATCH_SIZE", default=64)
    max_batch_chars = (
        args.max_batch_chars if args.max_batch_chars is not None else env_int("EMBED_MAX_BATCH_CHARS", default=8000)
    )
    max_text_chars = (
        args.max_text_chars if args.max_text_chars is not None else env_int("EMBED_MAX_TEXT_CHARS", default=4000)
    )

    # 벡터 인덱스 로드
    index_dir = Path(args.index_dir or env_str("INDEX_DIR", default="./local_index") or "./local_index").resolve()
    store: matcher.LocalVectorStore | matcher.PgVectorStore
    index_books: list[str] = []
    index_items_count = 0

    if args.backend == "local":
        store = matcher.LocalVectorStore(index_dir)
        store.load()
        index_items = store.meta.get("items", [])
        index_items_count = len(index_items)
        index_books = sorted({it["doc_id"] for it in index_items})
        index_embed_model = store.meta.get("embed_model")
        embed_model = args.embed_model or env_str("EMBED_MODEL") or index_embed_model or "text-embedding-3-small"
        if index_embed_model and embed_model != index_embed_model:
            print(
                f"[경고] 인덱스 임베딩 모델({index_embed_model})과 현재 설정({embed_model})이 다릅니다.",
                file=sys.stderr,
            )
    else:
        dsn = args.dsn or env_str("DATABASE_URL")
        if not dsn:
            raise ValueError("pgvector 백엔드에는 --dsn 또는 DATABASE_URL이 필요합니다.")
        store = matcher.PgVectorStore(dsn)
        store.load_stats()
        embed_model = args.embed_model or env_str("EMBED_MODEL", default="text-embedding-3-small") or "text-embedding-3-small"

    monitor = ExamTracerMonitor()
    serve_mode = (args.input is None) or args.serve
    web_enabled = serve_mode or ((not args.no_web) and env_bool("WEB_UI", default=True))
    web_host = args.web_host or env_str("WEB_HOST", default="127.0.0.1") or "127.0.0.1"
    web_port = args.web_port if args.web_port is not None else env_int("WEB_PORT", default=8765)
    keep_web = serve_mode or args.keep_web or env_bool("KEEP_WEB", default=False)
    open_browser = args.open_browser or env_bool("OPEN_BROWSER", default=False)

    monitor.set_index_info(
        backend=args.backend,
        n_books=store.n_books,
        n_items=index_items_count,
        books=index_books,
        upload_enabled=web_enabled,
    )
    monitor.set_history(scan_report_history(out_dir))

    ctx = TracerContext(
        args=args,
        loaded_env=loaded_env,
        out_dir=out_dir,
        store=store,
        monitor=monitor,
        ocr_model=ocr_model,
        solve_model=solve_model,
        ir_model=ir_model,
        embed_model=embed_model,
        diff_model=diff_model,
        report_model=report_model,
        study_model=study_model,
        auto_solve=auto_solve,
        default_with_diff=default_with_diff,
        default_exec_report=default_exec_report,
        use_json_object=use_json_object,
        dpi=dpi,
        concurrency=concurrency,
        batch_size=batch_size,
        max_batch_chars=max_batch_chars,
        max_text_chars=max_text_chars,
        ocr_api_key=args.api_key or env_str("OCR_API_KEY", "OPENAI_API_KEY"),
        ocr_base_url=args.base_url or env_str("OCR_BASE_URL", "OPENAI_BASE_URL"),
        solve_api_key=args.api_key or env_str("SOLVE_API_KEY", "IR_API_KEY", "OPENAI_API_KEY"),
        solve_base_url=args.base_url or env_str("SOLVE_BASE_URL", "IR_BASE_URL", "OPENAI_BASE_URL"),
        ir_api_key=args.api_key or env_str("IR_API_KEY", "OPENAI_API_KEY"),
        ir_base_url=args.base_url or env_str("IR_BASE_URL", "OPENAI_BASE_URL"),
        embed_api_key=args.api_key or env_str("EMBED_API_KEY", "OPENAI_API_KEY"),
        embed_base_url=args.base_url or env_str("EMBED_BASE_URL", "OPENAI_BASE_URL"),
        diff_api_key=args.api_key or env_str("DIFF_API_KEY", "IR_API_KEY", "OPENAI_API_KEY"),
        diff_base_url=args.base_url or env_str("DIFF_BASE_URL", "IR_BASE_URL", "OPENAI_BASE_URL"),
    )

    job_lock = threading.Lock()

    def _on_upload(pdf_path: Path, opts: dict[str, Any]) -> None:
        current_store = ctx.store
        n_items_now = len(getattr(current_store, "meta", {}).get("items", []) or [])
        if n_items_now == 0:
            raise RuntimeError("교재 DB가 비어 있습니다. 먼저 부교재 PDF를 업로드해 교재 DB를 구성하세요.")
        if not job_lock.acquire(blocking=False):
            raise RuntimeError("이미 다른 시험지를 분석 중입니다.")

        def _worker() -> None:
            try:
                asyncio.run(
                    execute_exam_trace_job(
                        ctx,
                        pdf_path,
                        with_diff=opts.get("with_diff"),
                        resume=opts.get("resume"),
                        pages=opts.get("pages"),
                    )
                )
            except Exception as exc:
                print(f"[Upload Job] 분석 실패: {exc}", file=sys.stderr)
            finally:
                job_lock.release()

        threading.Thread(target=_worker, name="exam-trace-job", daemon=True).start()

    def _on_load_history(report_id: str) -> None:
        safe_id = Path(report_id).name
        target = out_dir / f"{safe_id}.report.json"
        if not target.is_file():
            raise FileNotFoundError(f"저장된 리포트를 찾을 수 없습니다: {safe_id}")
        snapshot = json.loads(target.read_text(encoding="utf-8"))
        study_path = out_dir / f"{safe_id}.dna_study.json"
        if study_path.is_file():
            try:
                study_data = json.loads(study_path.read_text(encoding="utf-8"))
                snapshot["study_set"] = study_data
                if study_data.get("dna") and not snapshot.get("exam_dna"):
                    snapshot["exam_dna"] = study_data["dna"]
            except Exception:
                pass
        if not snapshot.get("exam_dna") and snapshot.get("items"):
            snapshot["exam_dna"] = dna_studio.build_fallback_exam_dna(snapshot).model_dump()
        monitor.load_snapshot(snapshot)

    def _on_generate_study(opts: dict[str, Any]) -> None:
        if not job_lock.acquire(blocking=False):
            raise RuntimeError("이미 다른 작업이 진행 중입니다.")
        snap_now = monitor.get_snapshot_dict()
        if not (snap_now.get("items") or []):
            job_lock.release()
            raise RuntimeError("먼저 시험지를 분석하거나 이전 분석 기록을 선택해 주세요.")

        count = max(1, min(20, int(opts.get("count") or 8)))
        diff_prof = str(opts.get("difficulty_profile") or "balanced")
        if diff_prof not in ("balanced", "upper", "killer"):
            diff_prof = "balanced"
        focus_domain = (opts.get("focus_domain") or "").strip() or None
        focus_book = (opts.get("focus_book") or "").strip() or None

        study_api_key = ctx.args.api_key or env_str("STUDY_API_KEY", "SOLVE_API_KEY", "IR_API_KEY", "OPENAI_API_KEY")
        study_base_url = ctx.args.base_url or env_str("STUDY_BASE_URL", "SOLVE_BASE_URL", "IR_BASE_URL", "OPENAI_BASE_URL")
        if not study_api_key:
            job_lock.release()
            raise RuntimeError("변형 문제 생성 API 키가 필요합니다 (STUDY_API_KEY 또는 OPENAI_API_KEY).")

        monitor.start_study_generation(total=count, message="출처 부교재에서 기출 경향에 맞는 시드 선별 중...")

        def _study_worker() -> None:
            try:
                corpus_items = dna_studio.load_corpus_items_from_store(ctx.store)
                existing_dna_obj = None
                if snap_now.get("exam_dna") and not opts.get("refresh_dna"):
                    try:
                        existing_dna_obj = dna_studio.ExamDesignDNA.model_validate(snap_now["exam_dna"])
                    except Exception:
                        existing_dna_obj = None

                async def _run() -> dna_studio.StudySetResult:
                    client = AsyncOpenAI(api_key=study_api_key, base_url=study_base_url)
                    return await dna_studio.run_dna_study_generation(
                        client=client,
                        dna_model=ctx.report_model,
                        variant_model=ctx.study_model,
                        snapshot=snap_now,
                        corpus_items=corpus_items,
                        count=count,
                        difficulty_profile=diff_prof,  # type: ignore[arg-type]
                        focus_domain=focus_domain,
                        focus_book=focus_book,
                        concurrency=ctx.concurrency,
                        use_json_object=ctx.use_json_object,
                        existing_dna=existing_dna_obj,
                        on_dna=lambda d: monitor.set_exam_dna(d),
                        on_progress=lambda cur, tot, msg: monitor.update_study_progress(cur, tot, msg),
                        on_problem=lambda p: monitor.add_study_problem(p),
                    )

                study_res = asyncio.run(_run())
                study_dict = study_res.model_dump()
                monitor.finish_study_generation(study_set=study_dict)

                # Save standalone study artifacts alongside exam report
                exam_name = (snap_now.get("config") or {}).get("exam_name") or "exam"
                stem = Path(exam_name).stem
                study_json_path = out_dir / f"{stem}.dna_study.json"
                study_md_path = out_dir / f"{stem}.study.md"
                study_html_path = out_dir / f"{stem}.study.html"
                report_json_path = out_dir / f"{stem}.report.json"

                study_json_path.write_text(json.dumps(study_dict, ensure_ascii=False, indent=2), encoding="utf-8")
                study_md_path.write_text(dna_studio.build_study_markdown(study_res), encoding="utf-8")

                latest_snap = monitor.get_snapshot_dict()
                study_html_path.write_text(
                    render_standalone_html_report(latest_snap, default_page="study"),
                    encoding="utf-8",
                )
                if report_json_path.is_file():
                    try:
                        saved_rep = json.loads(report_json_path.read_text(encoding="utf-8"))
                        saved_rep["exam_dna"] = study_dict["dna"]
                        saved_rep["study_set"] = study_dict
                        report_json_path.write_text(json.dumps(saved_rep, ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        pass
                print(f"[Study] 예상 변형 {len(study_res.problems)}문항 저장 완료: {study_html_path}")
            except Exception as exc:
                print(f"[Study Job] 변형 문제 생성 실패: {exc}", file=sys.stderr)
                monitor.finish_study_generation(error=str(exc))
            finally:
                job_lock.release()

        threading.Thread(target=_study_worker, name="exam-study-job", daemon=True).start()

    # ------------------------------------------------------------------
    # Textbook corpus (DB) manager: 업로드 -> OCR/IR -> 임베딩/index 재구성
    # ------------------------------------------------------------------
    corpus_cfg = corpus_mod.build_corpus_config(
        corpus_dir=out_dir / "corpus",
        index_dir=index_dir if args.backend == "local" else index_dir,
        upload_dir=out_dir / "uploads",
        ocr_model=ocr_model,
        solve_model=solve_model,
        ir_model=ir_model,
        embed_model=embed_model,
        concurrency=concurrency,
        dpi=dpi,
        auto_solve=auto_solve,
        use_json_object=use_json_object,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    def _on_corpus_state(
        status: str,
        phase: str,
        message: str = "",
        completed: int = 0,
        total: int = 0,
        error: Optional[str] = None,
    ) -> None:
        monitor.set_corpus_state(status, phase, message, completed, total, error)

    def _on_corpus_book(book: dict[str, Any]) -> None:
        monitor.update_corpus_book(book)

    def _on_corpus_index_ready(store: Any, index_info: dict[str, Any]) -> None:
        ctx.store = store if store is not None else matcher.LocalVectorStore(index_dir)
        monitor.apply_index_info(index_info)
        if store is not None:
            print(f"[DB] 인덱스 재로드 완료 · 교재 {index_info.get('n_books')}권 {index_info.get('n_items')}문항")

    corpus_manager = corpus_mod.CorpusManager(
        corpus_cfg,
        on_state=_on_corpus_state,
        on_book=_on_corpus_book,
        on_index_ready=_on_corpus_index_ready,
        on_log=lambda msg, level="info": monitor.log(msg, level=level, phase="system"),
    )
    monitor.set_corpus_books(corpus_manager.books())
    if args.backend == "local":
        corpus_summary = corpus_manager.summary()
        index_item_count = len(getattr(ctx.store, "meta", {}).get("items", []) or [])
        if corpus_summary["n_items"] > 0 and index_item_count == 0:
            print("[DB] 기존 교재 IR이 감지되어 인덱스 재구성을 시작합니다...", file=sys.stderr)
            corpus_manager.rebuild()

    def _on_corpus_upload(pdf_path: Path, _opts: dict[str, Any]) -> None:
        if monitor.is_running:
            raise RuntimeError("시험지 분석 중에는 교재 DB를 변경할 수 없습니다.")
        corpus_manager.enqueue(pdf_path)

    def _on_corpus_reset() -> None:
        if monitor.is_running:
            raise RuntimeError("시험지 분석 중에는 초기화할 수 없습니다.")
        if corpus_manager.is_busy():
            raise RuntimeError("교재 인덱싱 중에는 초기화할 수 없습니다.")
        corpus_manager.reset()
        monitor.set_corpus_books([])

    web_server = None
    web_url: Optional[str] = None
    if web_enabled:
        web_server = create_tracer_web_server(
            monitor=monitor,
            host=web_host,
            port=web_port,
            upload_dir=out_dir / "uploads",
            on_upload=_on_upload,
            on_load_history=_on_load_history,
            on_generate_study=_on_generate_study,
            on_corpus_upload=_on_corpus_upload,
            on_corpus_reset=_on_corpus_reset,
        )
        web_url = web_server.start(open_browser=open_browser)
        print(f"[Web UI] 시험지 출처 분석기: {web_url}")

    try:
        if args.input:
            with job_lock:
                await execute_exam_trace_job(
                    ctx,
                    Path(args.input),
                    skip_ocr=args.skip_ocr,
                    skip_ir=args.skip_ir,
                )
        elif web_url:
            print(f"[Web UI] 브라우저에서 시험지 PDF를 드래그 앤 드롭해 분석을 시작하세요 ({web_url}). 종료: Ctrl+C")

        if web_server is not None and keep_web:
            if args.input:
                print(f"[Web UI] 서버 유지 중 ({web_url}). 새 시험지 PDF를 드래그 앤 드롭하거나 Ctrl+C로 종료하세요.")
            try:
                while True:
                    await asyncio.sleep(1.0)
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
        elif web_server is not None:
            await asyncio.sleep(1.0)
    finally:
        if web_server is not None:
            web_server.stop()
        if isinstance(store, matcher.PgVectorStore):
            store.close()


# =============================================================================
# 5. CLI 파서
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="시험지 PDF 출처 추적기 (인자 없이 실행하면 드래그 앤 드롭 Web UI 실행)"
    )
    p.add_argument(
        "input",
        nargs="?",
        default=None,
        help="입력 시험지 PDF 경로 (생략 시 Web UI 드래그 앤 드롭 모드로 실행)",
    )
    p.add_argument("--serve", action="store_true", help="분석 완료 후에도 드래그 앤 드롭 Web UI 서버 상시 유지")
    p.add_argument("--env-file", default=None, help=".env 파일 경로 (기본: 자동 탐색)")
    p.add_argument("--out-dir", default=None, help="중간 파일 및 리포트 저장 디렉터리 (기본: TRACE_OUT_DIR / ./output/traces)")

    p.add_argument("--backend", choices=["local", "pgvector"], default="local", help="인덱스 백엔드 (기본: local)")
    p.add_argument("--index-dir", default=None, help="local 모드 인덱스 디렉터리 (기본: INDEX_DIR / ./local_index)")
    p.add_argument("--dsn", default=None, help="pgvector 모드 DSN (기본: DATABASE_URL)")

    p.add_argument("--base-url", default=None, help="OpenAI 호환 API Base URL (기본: OPENAI_BASE_URL)")
    p.add_argument("--api-key", default=None, help="API 키 (기본: OPENAI_API_KEY)")
    p.add_argument("--ocr-model", default=None, help="시험지 Vision OCR 모델명")
    p.add_argument("--solve-model", default=None, help="자동 해설 생성 모델명")
    p.add_argument("--ir-model", default=None, help="3계층 IR 추출 모델명")
    p.add_argument("--embed-model", default=None, help="임베딩 모델명")
    p.add_argument("--diff-model", default=None, help="변형 Diff 진단 모델명")
    p.add_argument("--report-model", default=None, help="시험지 총평 리포트 작성 모델명 (기본: REPORT_MODEL / IR_MODEL)")
    p.add_argument("--study-model", default=None, help="예상 변형 문제 생성 모델명 (기본: STUDY_MODEL / SOLVE_MODEL / IR_MODEL)")

    p.add_argument("--dpi", type=int, default=None, help="시험지 PDF 렌더링 DPI (기본: DPI / 200)")
    p.add_argument("--concurrency", type=int, default=None, help="최대 동시 API 요청 수 (기본: CONCURRENCY / 6)")
    p.add_argument("--batch-size", type=int, default=None, help="임베딩 배치 최대 항목 수 (기본: 64)")
    p.add_argument("--max-batch-chars", type=int, default=None, help="임베딩 요청당 최대 총 문자 수 (기본: 8000)")
    p.add_argument("--max-text-chars", type=int, default=None, help="임베딩 단일 텍스트 최대 문자 수 (기본: 4000)")
    p.add_argument("--pages", default=None, help="시험지 테스트용 페이지 범위 (예: '1-3' 또는 '2')")
    p.add_argument("--resume", action="store_true", help="기존 .ocr/.solved/.ir3 캐시를 재사용하여 이어 실행")
    p.add_argument("--skip-ocr", action="store_true", help="OCR 생략 후 기존 .ocr.jsonl부터 실행")
    p.add_argument("--skip-ir", action="store_true", help="OCR/해설/IR 생략 후 기존 .ir3.jsonl로 매칭·리포트만 재실행")
    p.add_argument("--no-solve", action="store_true", help="해설 없는 문항의 자동 해설 생성 생략")
    p.add_argument("--no-diff", action="store_true", help="LLM 변형 연산자 Diff 생략")
    p.add_argument("--no-executive-report", action="store_true", help="LLM 총평 생략 (통계 기반 요약 리포트만 생성)")
    p.add_argument("--no-json-object", action="store_true", help="response_format={'type':'json_object'} 미지원 서버용")

    p.add_argument("--top-k", type=int, default=30, help="1차 하이브리드 검색 후보 수")
    p.add_argument("--top-candidates", type=int, default=3, help="리포트에 표시할 문항별 상위 후보 수 (기본: 3)")
    p.add_argument("--unknown-thresh", type=float, default=0.56, help="자체 출제 판정 점수 하한")
    p.add_argument("--residual-tau", type=float, default=0.72, help="잔여 단계 편입 유사도 임계치")
    p.add_argument("--combo-lambda", type=float, default=0.08, help="조합 출처 개수 페널티 λ")
    p.add_argument("--bayes-alpha", type=float, default=0.45, help="시험지 사전확률 보정 지수 α")
    p.add_argument("--min-books-for-ibf", type=int, default=3, help="보편 유형 IBF 필터 활성화 최소 교재 수")

    p.add_argument("--no-web", action="store_true", help="실시간 진행 상황 Web UI 비활성화")
    p.add_argument("--web-host", default=None, help="Web UI 호스트 (기본: WEB_HOST / 127.0.0.1)")
    p.add_argument("--web-port", type=int, default=None, help="Web UI 포트 (기본: WEB_PORT / 8765)")
    p.add_argument("--open-browser", action="store_true", help="실행 시 기본 브라우저로 Web UI 자동 열기")
    p.add_argument("--keep-web", action="store_true", help="완료 후에도 Ctrl+C까지 Web UI 서버 유지")
    return p


if __name__ == "__main__":
    parser = build_arg_parser()
    asyncio.run(run_exam_trace(parser.parse_args()))
