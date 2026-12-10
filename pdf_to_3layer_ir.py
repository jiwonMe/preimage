#!/usr/bin/env python3
"""
PDF -> Parallel Vision OCR (JSONL) -> Multi-page Merge -> Parallel 3-Layer IR (JSONL)
OpenAI-compatible API 기반 수학 기출/부교재 파이프라인
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal, Optional

import fitz  # PyMuPDF
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from env_utils import env_bool as _env_bool, env_int as _env_int, env_str as _env_str, load_env_file
from web_ui import MonitorWebServer, PipelineMonitor


# =============================================================================
# 1. Pydantic 스키마 정의 (Stage 1: OCR / Stage 2: 3-Layer IR)
# =============================================================================

class OCRItem(BaseModel):
    item_key: str = Field(
        ...,
        description="문항 고유 식별자 (예: '공통_9', '미적분_28', '기하_29'). 과목 구분 없으면 번호만 표기."
    )
    section: Optional[str] = Field(
        None,
        description="과목/영역명 (예: '공통', '확률과 통계', '미적분', '기하', '수1', '수2')"
    )
    problem_number: Optional[str] = Field(None, description="문항 번호 (예: '9', '28')")
    is_continuation: bool = Field(
        False,
        description="이전 페이지 문항 또는 해설이 이어지는 조각이면 true"
    )
    problem_text: str = Field(
        "",
        description="문항 본문 전체 (수식은 인라인 $...$ 또는 $$...$$ LaTeX 사용). 해설 이어짐 페이지면 빈 문자열."
    )
    choices: list[str] = Field(default_factory=list, description="객관식 선지 목록 (단답형이면 빈 리스트)")
    answer: Optional[str] = Field(None, description="정답 (예: '④', '144')")
    solution_text: str = Field("", description="풀이/해설 본문 (LaTeX 포함)")
    alt_solution_text: Optional[str] = Field(None, description="다른 풀이가 있을 경우 기재")
    figure_description: Optional[str] = Field(
        None,
        description="도형·그래프·표가 있을 경우 점/선/곡선/좌표/위상 관계를 수학적으로 기술"
    )
    caution_or_notes: Optional[str] = Field(None, description="주의사항, 핵심 요약, 문항 설계 의도 등 부가 텍스트")


class PageOCRResult(BaseModel):
    page_num: int = Field(..., description="1-based PDF 페이지 번호")
    page_type: Literal["cover", "toc", "problem", "continuation", "other"] = Field(
        ...,
        description="페이지 유형: cover(표지), toc(목차), problem(문항 시작), continuation(이전 문항/해설 이어짐), other"
    )
    items: list[OCRItem] = Field(default_factory=list, description="해당 페이지에 포함된 문항/이어짐 목록")


class Layer1NormalizedSlots(BaseModel):
    domain: str = Field(..., description="세부 단원 (예: '수2_미분_접선', '미적분_역함수미분', '기하_정사영')")
    question_format: Literal["multiple_choice", "short_answer", "true_false_bogi", "fill_in_blank", "essay"] = Field(
        ..., description="문항 형식"
    )
    objects: list[str] = Field(
        ...,
        description="변수/상수를 일반화한 수학적 대상 목록 (예: ['최고차항 계수 양수인 삼차함수 f', '구간 (0, pi/2) 위 초월함수'])"
    )
    conditions: list[str] = Field(
        ...,
        description="원자적 조건 목록 (수치·변수명을 정규화한 구조적 표현 포함)"
    )
    target: str = Field(..., description="최종적으로 구하는 값/대상의 일반화된 형태")
    canonical_problem_summary: str = Field(
        ...,
        description="구체적 수치와 변수명을 제거하고 수학적 뼈대만 남긴 1~2문장 정규화 요약 (벡터 임베딩용)"
    )


class ReasoningStep(BaseModel):
    step_id: str = Field(..., description="단계 ID (예: 'S1', 'S2')")
    lemma_title: str = Field(..., description="핵심 중간 도달점/발상 이름 (예: '분자 완전제곱 인수 결정', 'g\\'(t)=-s 항 상쇄')")
    action: str = Field(..., description="해당 단계에서 수행하는 수학적 추론 설명 (벡터 임베딩용)")
    canonical_math: Optional[str] = Field(
        None,
        description="핵심 관계식을 정규화한 수식 (예: '(x-a)^2 | (x-c)f(x)', 'g\\'(t) = -s')"
    )
    depends_on: list[str] = Field(default_factory=list, description="선행 의존 step_id 목록 (DAG 간선)")
    weight_hint: Literal["core", "supporting", "routine"] = Field(
        ...,
        description="core(핵심 발상/변별 포인트), supporting(중간 연결), routine(단순 전개/사칙연산)"
    )


class Layer2ReasoningDAG(BaseModel):
    key_idea_summary: str = Field(..., description="풀이의 핵심 논리 흐름 요약")
    steps: list[ReasoningStep] = Field(..., description="원자적 추론 단계 DAG")
    alternative_paths: list[str] = Field(
        default_factory=list,
        description="다른 풀이 경로가 존재할 경우 핵심 접근 요약"
    )


class Layer3Fingerprints(BaseModel):
    symbolic_canonical_forms: list[str] = Field(
        default_factory=list,
        description="삼각·로그 항등식 변환, 1차 도함수 정규화, 평행이동 제거 후 남는 표준 수식 지문 (예: \"f'(x)=x/cos^2(x)\")"
    )
    mathematical_invariants: list[str] = Field(
        default_factory=list,
        description="차수, 대칭성, 홀짝 점화식 구조, 고정 넓이/불변량 등"
    )
    geometric_topology: list[str] = Field(
        default_factory=list,
        description="도형 문항의 점·선·면 위상 관계 (예: '원 내접 사각형 ABCD + CB=CD', '직육면체 + RS||EF + 정사영')"
    )
    micro_fingerprints: list[str] = Field(
        default_factory=list,
        description="특정 교재/기출만의 고유 지문 (특이 계수비, 보기 ㄱ·ㄴ·ㄷ 연쇄 패턴, 특이 경계 함정 등)"
    )
    concept_tags: list[str] = Field(default_factory=list, description="표준 교육과정 개념 태그 (Sparse 검색용)")


class ThreeLayerIR(BaseModel):
    layer1_slots: Layer1NormalizedSlots
    layer2_dag: Layer2ReasoningDAG
    layer3_fingerprints: Layer3Fingerprints


class GeneratedSolution(BaseModel):
    answer: Optional[str] = Field(
        None,
        description="도출한 최종 정답 (객관식이면 ①~⑤ 또는 값, 단답형이면 수치/식)"
    )
    solution_text: str = Field(
        ...,
        description="단계별 표준 수학 풀이 (모든 수식은 LaTeX $...$ 또는 $$...$$ 사용, 핵심 중간 도달점과 논리 근거 명시)"
    )
    alt_solution_text: Optional[str] = Field(
        None,
        description="유의미한 다른 풀이가 있을 경우에만 기재, 없으면 null"
    )


class SolvedItemRecord(BaseModel):
    item_key: str
    answer: Optional[str] = None
    solution_text: str
    alt_solution_text: Optional[str] = None


class MergedProblem(BaseModel):
    doc_id: str
    source_pdf: str
    item_key: str
    section: Optional[str] = None
    problem_number: Optional[str] = None
    pages: list[int]
    problem_text: str
    choices: list[str] = Field(default_factory=list)
    answer: Optional[str] = None
    solution_text: str
    alt_solution_text: Optional[str] = None
    figure_description: Optional[str] = None
    caution_or_notes: Optional[str] = None
    solution_generated: bool = False


class FinalIRRecord(BaseModel):
    doc_id: str
    source_pdf: str
    item_key: str
    section: Optional[str] = None
    problem_number: Optional[str] = None
    pages: list[int]
    problem_text: str
    choices: list[str] = Field(default_factory=list)
    answer: Optional[str] = None
    solution_text: str
    solution_generated: bool = False
    figure_description: Optional[str] = None
    ir: ThreeLayerIR


# =============================================================================
# 2. 프롬프트 정의
# =============================================================================

OCR_SYSTEM_PROMPT = """당신은 한국 고등학교 수학 시험지 및 해설서 전문 OCR 파서입니다.
주어진 PDF 페이지 이미지를 정확하게 판독하여 지정된 JSON 스키마로만 응답하세요.

[엄수 규칙]
1. 모든 수학 기호와 수식은 반드시 LaTeX($...$ 또는 $$...$$)로 정확히 복원하세요.
2. JSON 문자열 내부의 모든 백슬래시(\\)는 반드시 이중 이스케이프(\\\\)하세요. (예: "\\\\frac{1}{2}", "\\\\cos x")
3. 페이지 상단 헤더/배지/제목에서 과목(공통, 확률과 통계, 미적분, 기하 등)과 문항 번호를 파악해 item_key를 일관되게 지정하세요. (예: "미적분_28", "공통_11")
4. 표지(cover)나 목차(toc) 페이지라면 page_type을 해당 값으로 설정하고 items는 빈 배열 []로 반환하세요.
5. 이전 페이지에서 문항의 해설이 이어지는 페이지("XX번 해설 이어짐" 등)는 page_type="continuation", 해당 item의 is_continuation=true로 설정하고 이어지는 해설/다른 풀이/주의 내용을 빠짐없이 추출하세요.
6. 도형, 그래프, 그림이 있으면 figure_description에 점·선·곡선·내접/외접·평행/수직·좌표 관계를 빠짐없이 기술하세요.
7. 출력은 순수 JSON 객체 하나만 반환하세요. 마크다운 코드펜스나 부가 설명을 넣지 마세요."""


SOLVE_SYSTEM_PROMPT = """당신은 한국 고등학교·수능 수학 문항의 표준 해설을 작성하는 전문 수학 풀이 엔진입니다.
주어진 수학 문항을 정확하게 풀이하여 지정된 JSON 스키마로만 응답하세요.

[해설 작성 규칙]
1. 모든 수식과 수학 기호는 반드시 LaTeX($...$ 또는 $$...$$)로 정확히 작성하세요.
2. 단순 계산 결과만 나열하지 말고, 핵심 아이디어·중간 정리(Lemma)·경계 조건 확인·경우 나누기 등 논리적 추론 단계가 드러나도록 단계별 표준 풀이를 작성하세요.
3. 입력에 [정답]이 이미 주어졌다면 풀이 과정이 해당 정답과 일치하는지 검산하세요. 정답이 없다면 직접 도출한 최종 정답을 answer 필드에 기재하세요.
4. JSON 문자열 내부의 모든 백슬래시(\\)는 반드시 이중 이스케이프(\\\\)하세요.
5. 출력은 순수 JSON 객체 하나만 반환하세요. 마크다운 코드펜스나 부가 설명을 넣지 마세요."""


IR_SYSTEM_PROMPT = """당신은 한국 고교·수능 수학 문항 출처 추적 및 변형 탐지 시스템의 3계층 IR(Intermediate Representation) 추출 엔진입니다.
주어진 수학 문항과 해설을 분석해 아래 3개 계층의 구조화된 JSON을 생성하세요.

[3계층 추출 지침]
1. Layer 1 (정규화 슬롯):
   - 구체적인 상수나 변수명(x, t, a, k 등)을 추상화하여 문제의 뼈대(대상, 원자적 조건, 목표)를 추출하세요.
   - canonical_problem_summary는 수치·변수 치환에 강하도록 수학적 구조 중심으로 1~2문장으로 작성하세요.
2. Layer 2 (추론 단계 DAG):
   - 단순 사칙연산 전개가 아니라 '수학적 중간 도달점(Key Lemma)' 단위로 3~7개 단계를 분해하세요.
   - 각 단계의 선행 의존 관계(depends_on)와 중요도(core / supporting / routine)를 정확히 태깅하세요.
   - 해설이 없거나 불완전하면 직접 표준 풀이를 구성해 추론 단계 DAG를 완성하세요.
3. Layer 3 (불변량·미세 지문):
   - symbolic_canonical_forms: 삼각/로그 항등식 정리(예: -ln(sec x) -> ln(cos x)), 1차 도함수 표준형(예: f'(x)=x/cos^2(x)), 평행이동 제거 표준식 등 대수적 동형성을 포착할 수 있는 수식을 반드시 기록하세요.
   - geometric_topology: 도형/그래프 문항의 점·선·면 위상 관계를 기록하세요.
   - micro_fingerprints: 흔한 기본 유형과 구별되는 특이 조건, 경계 함정, 보기 ㄱ·ㄴ·ㄷ 연쇄 패턴, 특이 점화식 구조 등을 기록하세요.
4. JSON 문자열 내부의 모든 백슬래시는 반드시 이중 이스케이프(\\\\)하세요.
5. 출력은 순수 JSON 객체 하나만 반환하세요."""


# =============================================================================
# 3. 유틸리티: JSON 파싱, PDF 렌더링, JSONL I/O
# =============================================================================

def extract_json_text(raw: str) -> str:
    """마크다운 코드 블록 등으로 감싸진 경우 순수 JSON 문자열만 추출."""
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
    r"""LLM이 LaTeX 백슬래시(\frac, \sin 등)를 단일 백슬래시로 출력했을 때 복구 시도."""
    # 유효한 JSON 이스케이프(\", \\, \/, \b, \f, \n, \r, \t, \uXXXX)가 아닌 백슬래시를 이중화
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", json_str)


def parse_and_validate(raw: str, model_cls: type[BaseModel]):
    json_str = extract_json_text(raw)
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        repaired = repair_invalid_json_escapes(json_str)
        data = json.loads(repaired)
    return model_cls.model_validate(data)


def render_pdf_pages_b64(
    pdf_path: Path,
    dpi: int = 180,
    page_range: Optional[tuple[int, int]] = None,
    monitor: Optional[PipelineMonitor] = None,
) -> list[tuple[int, str]]:
    """PDF 페이지를 메모리에서 PNG로 렌더링해 (1-based page_num, base64_str) 리스트 반환."""
    results: list[tuple[int, str]] = []
    with fitz.open(pdf_path) as doc:
        total = len(doc)
        start_p = page_range[0] if page_range else 1
        end_p = min(page_range[1], total) if page_range else total
        target_count = max(0, end_p - start_p + 1)
        if monitor is not None:
            monitor.start_phase(
                "render",
                total=target_count,
                message=f"p.{start_p}~p.{end_p} 렌더링 중 (DPI={dpi})",
            )
        for idx, p in enumerate(range(start_p, end_p + 1), start=1):
            page = doc[p - 1]
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            png_bytes = pix.tobytes("png")
            b64 = base64.b64encode(png_bytes).decode("ascii")
            results.append((p, b64))
            if monitor is not None:
                monitor.update_phase(
                    "render",
                    completed=idx,
                    message=f"p.{p} 렌더링 완료 ({idx}/{target_count})",
                )
        if monitor is not None:
            monitor.finish_phase("render", message=f"{target_count}페이지 렌더링 완료 (DPI={dpi})")
    return results


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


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


def parse_page_range(spec: Optional[str]) -> Optional[tuple[int, int]]:
    if not spec:
        return None
    if "-" in spec:
        a, b = spec.split("-", 1)
        return (int(a), int(b))
    n = int(spec)
    return (n, n)


# =============================================================================
# 4. Stage 1: 병렬 Vision OCR
# =============================================================================

async def ocr_single_page(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    model: str,
    page_num: int,
    img_b64: str,
    max_retries: int = 3,
    use_json_object: bool = True,
    monitor: Optional[PipelineMonitor] = None,
) -> PageOCRResult:
    schema_hint = json.dumps(PageOCRResult.model_json_schema(), ensure_ascii=False)
    user_text = (
        f"이 이미지는 PDF의 {page_num}페이지입니다. "
        f"page_num을 반드시 {page_num}으로 설정하고 아래 JSON 스키마에 맞춰 OCR 결과를 반환하세요.\n\n"
        f"Schema:\n{schema_hint}"
    )

    kwargs: dict = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": OCR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_b64}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
    }
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}

    last_err: Optional[Exception] = None
    async with sem:
        t0 = time.monotonic()
        if monitor is not None:
            monitor.update_ocr_page(page_num, "running")
        for attempt in range(1, max_retries + 1):
            try:
                resp = await client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                parsed: PageOCRResult = parse_and_validate(content, PageOCRResult)
                parsed.page_num = page_num
                if monitor is not None:
                    monitor.update_ocr_page(
                        page_num,
                        "done",
                        page_type=parsed.page_type,
                        items_count=len(parsed.items),
                        item_keys=[it.item_key for it in parsed.items],
                        retries=attempt - 1,
                        duration_sec=time.monotonic() - t0,
                    )
                return parsed
            except (json.JSONDecodeError, ValidationError, Exception) as exc:
                last_err = exc
                wait_sec = min(2 ** attempt, 16)
                err_msg = f"{type(exc).__name__}: {exc}"
                print(
                    f"[OCR p.{page_num}] 시도 {attempt}/{max_retries} 실패: {err_msg} "
                    f"({wait_sec}s 후 재시도)",
                    file=sys.stderr,
                )
                if monitor is not None:
                    if attempt < max_retries:
                        monitor.update_ocr_page(page_num, "retrying", retries=attempt, error=err_msg)
                        monitor.log(
                            f"p.{page_num} 시도 {attempt}/{max_retries} 실패 ({wait_sec}s 후 재시도): {err_msg}",
                            level="warn",
                            phase="stage1_ocr",
                        )
                    else:
                        monitor.update_ocr_page(
                            page_num,
                            "error",
                            retries=attempt,
                            duration_sec=time.monotonic() - t0,
                            error=err_msg,
                        )
                        monitor.log(
                            f"p.{page_num} 최대 재시도 초과: {err_msg}",
                            level="error",
                            phase="stage1_ocr",
                        )
                await asyncio.sleep(wait_sec)

    raise RuntimeError(f"[OCR p.{page_num}] 최대 재시도 초과: {last_err}")


async def run_stage1_ocr(
    client: AsyncOpenAI,
    pdf_path: Path,
    ocr_jsonl_path: Path,
    model: str,
    dpi: int,
    concurrency: int,
    page_range: Optional[tuple[int, int]],
    resume: bool,
    use_json_object: bool,
    monitor: Optional[PipelineMonitor] = None,
) -> list[PageOCRResult]:
    existing_by_page: dict[int, PageOCRResult] = {}
    if resume and ocr_jsonl_path.exists():
        for row in load_jsonl(ocr_jsonl_path):
            res = PageOCRResult.model_validate(row)
            existing_by_page[res.page_num] = res
        msg = f"[Stage 1] 기존 OCR 캐시 {len(existing_by_page)}페이지 로드됨."
        print(msg)
        if monitor is not None:
            monitor.log(msg, phase="stage1_ocr")

    rendered = await asyncio.to_thread(
        render_pdf_pages_b64,
        pdf_path,
        dpi,
        page_range,
        monitor,
    )
    rendered_nums = [p for p, _ in rendered]
    todo = [(p, b64) for p, b64 in rendered if p not in existing_by_page]
    msg = f"[Stage 1] 전체 {len(rendered)}페이지 중 {len(todo)}페이지 병렬 OCR 시작 (concurrency={concurrency})"
    print(msg)

    if monitor is not None:
        cached_summary = {
            p: {
                "page_type": res.page_type,
                "items_count": len(res.items),
                "item_keys": [it.item_key for it in res.items],
            }
            for p, res in existing_by_page.items()
            if p in rendered_nums
        }
        monitor.start_phase(
            "stage1_ocr",
            total=len(rendered),
            cached=len(cached_summary),
            message=f"{len(todo)}페이지 OCR 진행 중 (캐시 {len(cached_summary)})",
        )
        monitor.init_ocr_pages(rendered_nums, cached_summary)
        monitor.log(msg, phase="stage1_ocr")

    if not resume:
        reset_jsonl(ocr_jsonl_path)

    sem = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(
            ocr_single_page(
                client=client,
                sem=sem,
                model=model,
                page_num=p,
                img_b64=b64,
                use_json_object=use_json_object,
                monitor=monitor,
            )
        )
        for p, b64 in todo
    ]

    completed_count = 0
    for coro in asyncio.as_completed(tasks):
        res = await coro
        existing_by_page[res.page_num] = res
        append_jsonl(ocr_jsonl_path, res.model_dump())
        completed_count += 1
        done_msg = (
            f"[Stage 1] ({completed_count}/{len(todo)}) p.{res.page_num} 완료 "
            f"- type={res.page_type}, items={len(res.items)}"
        )
        print(done_msg)
        if monitor is not None:
            monitor.log(done_msg, phase="stage1_ocr")

    ordered = [existing_by_page[p] for p in sorted(existing_by_page.keys())]
    save_jsonl(ocr_jsonl_path, [r.model_dump() for r in ordered])
    save_msg = f"[Stage 1] 중간 OCR JSONL 저장 완료: {ocr_jsonl_path} ({len(ordered)} pages)"
    print(save_msg)
    if monitor is not None:
        monitor.mark_output_saved("ocr")
        monitor.finish_phase("stage1_ocr", message=f"{len(ordered)}페이지 저장 완료")
        monitor.log(save_msg, phase="stage1_ocr")
    return ordered


# =============================================================================
# 5. 중간 병합: 멀티페이지 문항/해설 Stitching
# =============================================================================

def merge_ocr_pages_to_items(
    ocr_pages: list[PageOCRResult],
    pdf_path: Path,
) -> list[MergedProblem]:
    doc_id = pdf_path.stem
    merged: list[MergedProblem] = []
    by_key_idx: dict[str, int] = {}

    for page in sorted(ocr_pages, key=lambda x: x.page_num):
        if page.page_type in ("cover", "toc", "other") and not page.items:
            continue

        for item in page.items:
            is_cont = (
                page.page_type == "continuation"
                or item.is_continuation
                or (
                    not item.problem_text.strip()
                    and bool(item.solution_text.strip() or item.caution_or_notes or item.choices or item.answer)
                )
            )

            target_idx: Optional[int] = None
            if is_cont:
                if item.item_key in by_key_idx:
                    target_idx = by_key_idx[item.item_key]
                elif merged and not (not item.problem_text.strip() and not item.solution_text.strip() and item.answer):
                    target_idx = len(merged) - 1

            if target_idx is not None:
                prev = merged[target_idx]
                if page.page_num not in prev.pages:
                    prev.pages.append(page.page_num)
                if item.problem_text.strip():
                    prev.problem_text = (prev.problem_text + "\n" + item.problem_text.strip()).strip()
                if item.choices:
                    for ch in item.choices:
                        if ch not in prev.choices:
                            prev.choices.append(ch)
                if item.answer and not prev.answer:
                    prev.answer = item.answer
                if item.solution_text.strip():
                    prev.solution_text = (prev.solution_text + "\n\n" + item.solution_text).strip()
                if item.alt_solution_text and item.alt_solution_text.strip():
                    prev.alt_solution_text = (
                        (prev.alt_solution_text or "") + "\n\n" + item.alt_solution_text
                    ).strip()
                if item.figure_description and item.figure_description.strip():
                    prev.figure_description = (
                        (prev.figure_description or "") + "\n" + item.figure_description
                    ).strip()
                if item.caution_or_notes and item.caution_or_notes.strip():
                    prev.caution_or_notes = (
                        (prev.caution_or_notes or "") + "\n" + item.caution_or_notes
                    ).strip()
            else:
                if not item.problem_text.strip() and not item.solution_text.strip():
                    continue
                # 동일 item_key 충돌 방지 (예: 서로 다른 선택과목의 같은 번호가 동일 키로 뽑힌 경우)
                unique_key = item.item_key.strip() or f"p{page.page_num}"
                if unique_key in by_key_idx:
                    unique_key = f"{unique_key}_p{page.page_num}"

                rec = MergedProblem(
                    doc_id=doc_id,
                    source_pdf=pdf_path.name,
                    item_key=unique_key,
                    section=item.section,
                    problem_number=item.problem_number,
                    pages=[page.page_num],
                    problem_text=item.problem_text.strip(),
                    choices=item.choices,
                    answer=item.answer,
                    solution_text=item.solution_text.strip(),
                    alt_solution_text=item.alt_solution_text,
                    figure_description=item.figure_description,
                    caution_or_notes=item.caution_or_notes,
                )
                by_key_idx[unique_key] = len(merged)
                merged.append(rec)

    return merged


# =============================================================================
# 5.5. 해설 미포함 문항 자동 해설 생성 (Stage 1.5)
# =============================================================================

async def generate_solution_single_item(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    model: str,
    item: MergedProblem,
    max_retries: int = 3,
    use_json_object: bool = True,
    monitor: Optional[PipelineMonitor] = None,
) -> SolvedItemRecord:
    schema_hint = json.dumps(GeneratedSolution.model_json_schema(), ensure_ascii=False)

    payload_parts = [
        f"[문항 ID] {item.item_key} (영역: {item.section or '미상'}, 페이지: {item.pages})",
        f"[문항 본문]\n{item.problem_text}",
    ]
    if item.choices:
        payload_parts.append("[선지]\n" + "\n".join(item.choices))
    if item.figure_description:
        payload_parts.append(f"[도형/그래프 설명]\n{item.figure_description}")
    if item.answer:
        payload_parts.append(f"[정답] {item.answer}")

    user_prompt = (
        "\n\n".join(payload_parts)
        + "\n\n위 문항의 정확한 표준 풀이를 아래 JSON 스키마에 맞춰 생성하세요.\n\n"
        + f"Schema:\n{schema_hint}"
    )

    kwargs: dict = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SOLVE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}

    last_err: Optional[Exception] = None
    async with sem:
        t0 = time.monotonic()
        if monitor is not None:
            monitor.update_solve_item(item.item_key, "running")
        for attempt in range(1, max_retries + 1):
            try:
                resp = await client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                parsed: GeneratedSolution = parse_and_validate(content, GeneratedSolution)
                rec = SolvedItemRecord(
                    item_key=item.item_key,
                    answer=parsed.answer,
                    solution_text=parsed.solution_text.strip(),
                    alt_solution_text=parsed.alt_solution_text.strip() if parsed.alt_solution_text else None,
                )
                if monitor is not None:
                    monitor.update_solve_item(
                        item.item_key,
                        "done",
                        answer=rec.answer or item.answer,
                        solution_text=rec.solution_text,
                        retries=attempt - 1,
                        duration_sec=time.monotonic() - t0,
                    )
                return rec
            except (json.JSONDecodeError, ValidationError, Exception) as exc:
                last_err = exc
                wait_sec = min(2 ** attempt, 16)
                err_msg = f"{type(exc).__name__}: {exc}"
                print(
                    f"[Solve {item.item_key}] 시도 {attempt}/{max_retries} 실패: {err_msg} "
                    f"({wait_sec}s 후 재시도)",
                    file=sys.stderr,
                )
                if monitor is not None:
                    if attempt < max_retries:
                        monitor.update_solve_item(item.item_key, "retrying", retries=attempt, error=err_msg)
                        monitor.log(
                            f"{item.item_key} 해설 생성 시도 {attempt}/{max_retries} 실패 ({wait_sec}s 후 재시도): {err_msg}",
                            level="warn",
                            phase="solve",
                        )
                    else:
                        monitor.update_solve_item(
                            item.item_key,
                            "error",
                            retries=attempt,
                            duration_sec=time.monotonic() - t0,
                            error=err_msg,
                        )
                        monitor.log(
                            f"{item.item_key} 해설 생성 최대 재시도 초과: {err_msg}",
                            level="error",
                            phase="solve",
                        )
                await asyncio.sleep(wait_sec)

    raise RuntimeError(f"[Solve {item.item_key}] 최대 재시도 초과: {last_err}")


async def run_missing_solution_generation(
    client: AsyncOpenAI,
    merged_items: list[MergedProblem],
    solved_jsonl_path: Path,
    model: str,
    concurrency: int,
    resume: bool,
    use_json_object: bool,
    monitor: Optional[PipelineMonitor] = None,
) -> int:
    missing_items = [it for it in merged_items if not it.solution_text.strip() and it.problem_text.strip()]
    if not missing_items:
        msg = "[Solve] 모든 문항에 해설이 존재하여 해설 생성을 생략합니다."
        print(msg)
        if monitor is not None:
            monitor.skip_phase("solve", message="모든 문항에 해설이 존재해 생략됨")
            monitor.log(msg, phase="solve")
        return 0

    existing_by_key: dict[str, SolvedItemRecord] = {}
    if resume and solved_jsonl_path.exists():
        for row in load_jsonl(solved_jsonl_path):
            rec = SolvedItemRecord.model_validate(row)
            existing_by_key[rec.item_key] = rec
        cache_msg = f"[Solve] 기존 생성 해설 캐시 {len(existing_by_key)}문항 로드됨."
        print(cache_msg)
        if monitor is not None:
            monitor.log(cache_msg, phase="solve")

    todo = [it for it in missing_items if it.item_key not in existing_by_key]
    start_msg = (
        f"[Solve] 해설 미포함 {len(missing_items)}문항 중 {len(todo)}문항 병렬 해설 생성 시작 "
        f"(model={model}, concurrency={concurrency})"
    )
    print(start_msg)

    if monitor is not None:
        ordered_meta = [
            {"item_key": it.item_key, "section": it.section, "pages": it.pages, "answer": it.answer}
            for it in missing_items
        ]
        cached_summary = {
            it.item_key: {
                "answer": existing_by_key[it.item_key].answer or it.answer,
                "solution_text": existing_by_key[it.item_key].solution_text,
            }
            for it in missing_items
            if it.item_key in existing_by_key
        }
        monitor.start_phase(
            "solve",
            total=len(missing_items),
            cached=len(cached_summary),
            message=f"{len(todo)}문항 해설 생성 중 (캐시 {len(cached_summary)})",
        )
        monitor.init_solve_items(ordered_meta, cached_summary)
        monitor.log(start_msg, phase="solve")

    if not resume:
        reset_jsonl(solved_jsonl_path)

    sem = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(
            generate_solution_single_item(
                client=client,
                sem=sem,
                model=model,
                item=it,
                use_json_object=use_json_object,
                monitor=monitor,
            )
        )
        for it in todo
    ]

    completed_count = 0
    for coro in asyncio.as_completed(tasks):
        rec = await coro
        existing_by_key[rec.item_key] = rec
        append_jsonl(solved_jsonl_path, rec.model_dump())
        completed_count += 1
        done_msg = (
            f"[Solve] ({completed_count}/{len(todo)}) {rec.item_key} 해설 생성 완료 "
            f"- answer={rec.answer or '-'}, len={len(rec.solution_text)}자"
        )
        print(done_msg)
        if monitor is not None:
            monitor.log(done_msg, phase="solve")

    # 생성된 해설을 merged_items에 반영
    applied = 0
    for it in missing_items:
        solved = existing_by_key.get(it.item_key)
        if solved is None:
            continue
        it.solution_text = solved.solution_text
        it.solution_generated = True
        if not it.answer and solved.answer:
            it.answer = solved.answer
        if not it.alt_solution_text and solved.alt_solution_text:
            it.alt_solution_text = solved.alt_solution_text
        applied += 1

    ordered = [existing_by_key[it.item_key] for it in missing_items if it.item_key in existing_by_key]
    save_jsonl(solved_jsonl_path, [r.model_dump() for r in ordered])
    save_msg = f"[Solve] 생성 해설 JSONL 저장 완료: {solved_jsonl_path} ({len(ordered)} items)"
    print(save_msg)
    if monitor is not None:
        monitor.mark_output_saved("solved")
        monitor.finish_phase("solve", message=f"{applied}문항 해설 생성·반영 완료")
        monitor.log(save_msg, phase="solve")
    return applied


# =============================================================================
# 6. Stage 2: 병렬 3계층 IR 추출 및 JSONL 병합
# =============================================================================

def _ir_record_to_monitor_kwargs(rec: FinalIRRecord) -> dict:
    ir = rec.ir
    steps = [st.model_dump() for st in ir.layer2_dag.steps]
    return {
        "domain": ir.layer1_slots.domain,
        "question_format": ir.layer1_slots.question_format,
        "steps_count": len(steps),
        "core_steps": sum(1 for st in ir.layer2_dag.steps if st.weight_hint == "core"),
        "summary": ir.layer1_slots.canonical_problem_summary,
        "key_idea": ir.layer2_dag.key_idea_summary,
        "steps": steps,
        "fingerprints": ir.layer3_fingerprints.model_dump(),
    }


async def extract_ir_single_item(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    model: str,
    item: MergedProblem,
    include_notes: bool = False,
    max_retries: int = 3,
    use_json_object: bool = True,
    monitor: Optional[PipelineMonitor] = None,
) -> FinalIRRecord:
    schema_hint = json.dumps(ThreeLayerIR.model_json_schema(), ensure_ascii=False)

    payload_parts = [
        f"[문항 ID] {item.item_key} (영역: {item.section or '미상'}, 페이지: {item.pages})",
        f"[문항 본문]\n{item.problem_text}",
    ]
    if item.choices:
        payload_parts.append("[선지]\n" + "\n".join(item.choices))
    if item.figure_description:
        payload_parts.append(f"[도형/그래프 설명]\n{item.figure_description}")
    if item.answer:
        payload_parts.append(f"[정답] {item.answer}")
    if item.solution_text:
        payload_parts.append(f"[해설]\n{item.solution_text}")
    if item.alt_solution_text:
        payload_parts.append(f"[다른 풀이]\n{item.alt_solution_text}")
    if include_notes and item.caution_or_notes:
        payload_parts.append(f"[참고/주의]\n{item.caution_or_notes}")

    user_prompt = (
        "\n\n".join(payload_parts)
        + "\n\n위 문항의 3계층 IR을 아래 JSON 스키마에 맞춰 생성하세요.\n\n"
        + f"Schema:\n{schema_hint}"
    )

    kwargs: dict = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": IR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}

    last_err: Optional[Exception] = None
    async with sem:
        t0 = time.monotonic()
        if monitor is not None:
            monitor.update_ir_item(item.item_key, "running")
        for attempt in range(1, max_retries + 1):
            try:
                resp = await client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                ir: ThreeLayerIR = parse_and_validate(content, ThreeLayerIR)
                rec = FinalIRRecord(
                    doc_id=item.doc_id,
                    source_pdf=item.source_pdf,
                    item_key=item.item_key,
                    section=item.section,
                    problem_number=item.problem_number,
                    pages=item.pages,
                    problem_text=item.problem_text,
                    choices=item.choices,
                    answer=item.answer,
                    solution_text=item.solution_text,
                    solution_generated=item.solution_generated,
                    figure_description=item.figure_description,
                    ir=ir,
                )
                if monitor is not None:
                    monitor.update_ir_item(
                        item.item_key,
                        "done",
                        retries=attempt - 1,
                        duration_sec=time.monotonic() - t0,
                        **_ir_record_to_monitor_kwargs(rec),
                    )
                return rec
            except (json.JSONDecodeError, ValidationError, Exception) as exc:
                last_err = exc
                wait_sec = min(2 ** attempt, 16)
                err_msg = f"{type(exc).__name__}: {exc}"
                print(
                    f"[IR {item.item_key}] 시도 {attempt}/{max_retries} 실패: {err_msg} "
                    f"({wait_sec}s 후 재시도)",
                    file=sys.stderr,
                )
                if monitor is not None:
                    if attempt < max_retries:
                        monitor.update_ir_item(item.item_key, "retrying", retries=attempt, error=err_msg)
                        monitor.log(
                            f"{item.item_key} 시도 {attempt}/{max_retries} 실패 ({wait_sec}s 후 재시도): {err_msg}",
                            level="warn",
                            phase="stage2_ir",
                        )
                    else:
                        monitor.update_ir_item(
                            item.item_key,
                            "error",
                            retries=attempt,
                            duration_sec=time.monotonic() - t0,
                            error=err_msg,
                        )
                        monitor.log(
                            f"{item.item_key} 최대 재시도 초과: {err_msg}",
                            level="error",
                            phase="stage2_ir",
                        )
                await asyncio.sleep(wait_sec)

    raise RuntimeError(f"[IR {item.item_key}] 최대 재시도 초과: {last_err}")


async def run_stage2_ir(
    client: AsyncOpenAI,
    merged_items: list[MergedProblem],
    ir_jsonl_path: Path,
    model: str,
    concurrency: int,
    resume: bool,
    include_notes: bool,
    use_json_object: bool,
    monitor: Optional[PipelineMonitor] = None,
) -> list[FinalIRRecord]:
    existing_by_key: dict[str, FinalIRRecord] = {}
    if resume and ir_jsonl_path.exists():
        for row in load_jsonl(ir_jsonl_path):
            rec = FinalIRRecord.model_validate(row)
            existing_by_key[rec.item_key] = rec
        cache_msg = f"[Stage 2] 기존 IR 캐시 {len(existing_by_key)}문항 로드됨."
        print(cache_msg)
        if monitor is not None:
            monitor.log(cache_msg, phase="stage2_ir")

    todo = [item for item in merged_items if item.item_key not in existing_by_key]
    start_msg = f"[Stage 2] 전체 {len(merged_items)}문항 중 {len(todo)}문항 병렬 3계층 IR 추출 시작 (concurrency={concurrency})"
    print(start_msg)

    if monitor is not None:
        ordered_meta = [
            {"item_key": it.item_key, "section": it.section, "pages": it.pages}
            for it in merged_items
        ]
        cached_summary = {
            it.item_key: _ir_record_to_monitor_kwargs(existing_by_key[it.item_key])
            for it in merged_items
            if it.item_key in existing_by_key
        }
        monitor.start_phase(
            "stage2_ir",
            total=len(merged_items),
            cached=len(cached_summary),
            message=f"{len(todo)}문항 IR 추출 진행 중 (캐시 {len(cached_summary)})",
        )
        monitor.init_ir_items(ordered_meta, cached_summary)
        monitor.log(start_msg, phase="stage2_ir")

    if not resume:
        reset_jsonl(ir_jsonl_path)

    sem = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(
            extract_ir_single_item(
                client=client,
                sem=sem,
                model=model,
                item=item,
                include_notes=include_notes,
                use_json_object=use_json_object,
                monitor=monitor,
            )
        )
        for item in todo
    ]

    completed_count = 0
    for coro in asyncio.as_completed(tasks):
        rec = await coro
        existing_by_key[rec.item_key] = rec
        append_jsonl(ir_jsonl_path, rec.model_dump())
        completed_count += 1
        done_msg = (
            f"[Stage 2] ({completed_count}/{len(todo)}) {rec.item_key} (p.{rec.pages}) 완료 "
            f"- domain={rec.ir.layer1_slots.domain}, steps={len(rec.ir.layer2_dag.steps)}"
        )
        print(done_msg)
        if monitor is not None:
            monitor.log(done_msg, phase="stage2_ir")

    ordered = [existing_by_key[item.item_key] for item in merged_items if item.item_key in existing_by_key]
    save_jsonl(ir_jsonl_path, [r.model_dump() for r in ordered])
    save_msg = f"[Stage 2] 최종 3계층 IR JSONL 저장 완료: {ir_jsonl_path} ({len(ordered)} items)"
    print(save_msg)
    if monitor is not None:
        monitor.mark_output_saved("ir")
        monitor.finish_phase("stage2_ir", message=f"{len(ordered)}문항 IR 저장 완료")
        monitor.log(save_msg, phase="stage2_ir")
    return ordered


# =============================================================================
# 7. 환경변수(.env) 로드 및 CLI 진입점
# =============================================================================

async def main_async(args: argparse.Namespace) -> None:
    loaded_env = load_env_file(args.env_file, script_dir=Path(__file__).resolve().parent)
    if loaded_env:
        print(f"[Env] 로드됨: {loaded_env}")

    pdf_path = Path(args.pdf).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {pdf_path}")

    out_dir_str = args.out_dir or _env_str("OUT_DIR", default="./output") or "./output"
    out_dir = Path(out_dir_str).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr_jsonl_path = out_dir / f"{pdf_path.stem}.ocr.jsonl"
    solved_jsonl_path = out_dir / f"{pdf_path.stem}.solved.jsonl"
    ir_jsonl_path = out_dir / f"{pdf_path.stem}.ir3.jsonl"

    ocr_model = args.ocr_model or _env_str("OCR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    ir_model = args.ir_model or _env_str("IR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    solve_model = args.solve_model or _env_str("SOLVE_MODEL", "IR_MODEL", "OPENAI_MODEL", default="gpt-4o") or "gpt-4o"
    auto_solve = (not args.no_solve) and _env_bool("AUTO_SOLVE", default=True)
    dpi = args.dpi if args.dpi is not None else _env_int("DPI", "OCR_DPI", default=180)
    concurrency = args.concurrency if args.concurrency is not None else _env_int("CONCURRENCY", default=6)
    use_json_object = not (args.no_json_object or _env_bool("NO_JSON_OBJECT", default=False))

    ocr_api_key = args.api_key or _env_str("OCR_API_KEY", "OPENAI_API_KEY")
    ocr_base_url = args.base_url or _env_str("OCR_BASE_URL", "OPENAI_BASE_URL")
    ir_api_key = args.api_key or _env_str("IR_API_KEY", "OPENAI_API_KEY")
    ir_base_url = args.base_url or _env_str("IR_BASE_URL", "OPENAI_BASE_URL")
    solve_api_key = args.api_key or _env_str("SOLVE_API_KEY", "IR_API_KEY", "OPENAI_API_KEY")
    solve_base_url = args.base_url or _env_str("SOLVE_BASE_URL", "IR_BASE_URL", "OPENAI_BASE_URL")

    if not args.skip_ocr and not ocr_api_key:
        raise ValueError(
            "OCR API 키가 필요합니다. --api-key 또는 .env/환경변수(OCR_API_KEY, OPENAI_API_KEY)를 설정하세요."
        )
    if not ir_api_key:
        raise ValueError(
            "IR API 키가 필요합니다. --api-key 또는 .env/환경변수(IR_API_KEY, OPENAI_API_KEY)를 설정하세요."
        )
    if auto_solve and not solve_api_key:
        raise ValueError(
            "해설 생성 API 키가 필요합니다. --api-key 또는 .env/환경변수(SOLVE_API_KEY, IR_API_KEY, OPENAI_API_KEY)를 설정하세요."
        )

    ir_client = AsyncOpenAI(api_key=ir_api_key, base_url=ir_base_url)
    if args.skip_ocr:
        ocr_client = None
    elif ocr_api_key == ir_api_key and ocr_base_url == ir_base_url:
        ocr_client = ir_client
    else:
        ocr_client = AsyncOpenAI(api_key=ocr_api_key, base_url=ocr_base_url)

    if not auto_solve:
        solve_client = None
    elif solve_api_key == ir_api_key and solve_base_url == ir_base_url:
        solve_client = ir_client
    else:
        solve_client = AsyncOpenAI(api_key=solve_api_key, base_url=solve_base_url)

    web_enabled = (not args.no_web) and _env_bool("WEB_UI", default=True)
    web_host = args.web_host or _env_str("WEB_HOST", default="127.0.0.1") or "127.0.0.1"
    web_port = args.web_port if args.web_port is not None else _env_int("WEB_PORT", default=8765)
    keep_web = args.keep_web or _env_bool("KEEP_WEB", default=False)
    open_browser = args.open_browser or _env_bool("OPEN_BROWSER", default=False)

    monitor: Optional[PipelineMonitor] = None
    web_server: Optional[MonitorWebServer] = None
    web_url: Optional[str] = None
    if web_enabled:
        monitor = PipelineMonitor()
        monitor.set_config(
            config={
                "pdf_name": pdf_path.name,
                "pdf_path": str(pdf_path),
                "ocr_model": ocr_model,
                "solve_model": solve_model,
                "auto_solve": auto_solve,
                "ir_model": ir_model,
                "dpi": dpi,
                "concurrency": concurrency,
                "pages": args.pages,
                "resume": args.resume,
                "skip_ocr": args.skip_ocr,
                "include_notes": args.include_notes,
                "json_object": use_json_object,
            },
            ocr_jsonl=str(ocr_jsonl_path),
            solved_jsonl=str(solved_jsonl_path) if auto_solve else None,
            ir_jsonl=str(ir_jsonl_path),
        )
        web_server = MonitorWebServer(monitor, host=web_host, port=web_port)
        web_url = web_server.start(open_browser=open_browser)
        print(f"[Web UI] 실시간 진행 상황 대시보드: {web_url}")
        if loaded_env:
            monitor.log(f".env 로드됨: {loaded_env}", phase="system")

    config_msg = (
        f"[Config] ocr_model={ocr_model}, solve_model={solve_model if auto_solve else 'disabled'}, "
        f"ir_model={ir_model}, dpi={dpi}, concurrency={concurrency}, json_object={use_json_object}"
    )
    print(config_msg)
    if monitor is not None:
        monitor.log(config_msg, phase="system")

    try:
        # Stage 1: PDF -> 중간 OCR JSONL
        if args.skip_ocr:
            if not ocr_jsonl_path.exists():
                raise FileNotFoundError(f"--skip-ocr 지정 시 기존 OCR 파일이 필요합니다: {ocr_jsonl_path}")
            ocr_pages = [PageOCRResult.model_validate(row) for row in load_jsonl(ocr_jsonl_path)]
            skip_msg = f"[Stage 1] 생략됨. 기존 OCR 로드: {ocr_jsonl_path} ({len(ocr_pages)} pages)"
            print(skip_msg)
            if monitor is not None:
                monitor.skip_phase("render", message="--skip-ocr 지정으로 생략됨")
                monitor.skip_phase("stage1_ocr", message=f"기존 OCR {len(ocr_pages)}페이지 로드됨")
                cached_summary = {
                    res.page_num: {
                        "page_type": res.page_type,
                        "items_count": len(res.items),
                        "item_keys": [it.item_key for it in res.items],
                    }
                    for res in ocr_pages
                }
                monitor.init_ocr_pages([res.page_num for res in ocr_pages], cached_summary)
                monitor.mark_output_saved("ocr")
                monitor.log(skip_msg, phase="stage1_ocr")
        else:
            assert ocr_client is not None
            ocr_pages = await run_stage1_ocr(
                client=ocr_client,
                pdf_path=pdf_path,
                ocr_jsonl_path=ocr_jsonl_path,
                model=ocr_model,
                dpi=dpi,
                concurrency=concurrency,
                page_range=parse_page_range(args.pages),
                resume=args.resume,
                use_json_object=use_json_object,
                monitor=monitor,
            )

        # 중간 병합: 멀티페이지 문항/해설 Stitching
        if monitor is not None:
            monitor.start_phase("merge", total=len(ocr_pages), message=f"{len(ocr_pages)}페이지 병합 중...")
        merged_items = merge_ocr_pages_to_items(ocr_pages, pdf_path)
        merge_msg = f"[Merge] {len(ocr_pages)}페이지 -> {len(merged_items)}개 독립 문항으로 병합 완료."
        print(merge_msg)
        if monitor is not None:
            monitor.set_merged_items(
                [
                    {
                        "item_key": it.item_key,
                        "section": it.section,
                        "pages": it.pages,
                        "answer": it.answer,
                        "has_solution": bool(it.solution_text.strip()),
                        "has_figure": bool(it.figure_description and it.figure_description.strip()),
                        "preview": (it.problem_text[:90] + ("..." if len(it.problem_text) > 90 else "")),
                    }
                    for it in merged_items
                ]
            )
            monitor.finish_phase("merge", message=f"{len(ocr_pages)}페이지 -> {len(merged_items)}문항")
            monitor.log(merge_msg, phase="merge")

        # Stage 1.5: 해설 미포함 문항 자동 해설 생성
        if auto_solve:
            assert solve_client is not None
            await run_missing_solution_generation(
                client=solve_client,
                merged_items=merged_items,
                solved_jsonl_path=solved_jsonl_path,
                model=solve_model,
                concurrency=concurrency,
                resume=args.resume,
                use_json_object=use_json_object,
                monitor=monitor,
            )
        else:
            if monitor is not None:
                monitor.skip_phase("solve", message="--no-solve 지정으로 생략됨")

        # Stage 2: 중간 OCR JSONL(+생성 해설) -> 최종 3계층 IR JSONL
        await run_stage2_ir(
            client=ir_client,
            merged_items=merged_items,
            ir_jsonl_path=ir_jsonl_path,
            model=ir_model,
            concurrency=concurrency,
            resume=args.resume,
            include_notes=args.include_notes,
            use_json_object=use_json_object,
            monitor=monitor,
        )

        if monitor is not None:
            monitor.finish_pipeline(success=True)
            monitor.log("전체 파이프라인이 정상 완료되었습니다.", phase="system")
    except Exception as exc:
        if monitor is not None:
            err_msg = f"{type(exc).__name__}: {exc}"
            monitor.finish_pipeline(success=False, error=err_msg)
            monitor.log(f"파이프라인 실패: {err_msg}", level="error", phase="system")
        raise
    finally:
        if web_server is not None:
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PDF 병렬 Vision OCR -> 중간 JSONL -> 3계층 IR JSONL 생성 파이프라인"
    )
    p.add_argument("pdf", help="입력 PDF 파일 경로")
    p.add_argument(
        "--env-file",
        default=None,
        help=".env 파일 경로 (기본: 현재 디렉터리 또는 스크립트 디렉터리의 .env 자동 탐색)",
    )
    p.add_argument("--out-dir", default=None, help="결과 JSONL 저장 디렉터리 (기본: OUT_DIR 또는 ./output)")
    p.add_argument("--base-url", default=None, help="OpenAI 호환 API Base URL (기본: OPENAI_BASE_URL)")
    p.add_argument("--api-key", default=None, help="API 키 (기본: OPENAI_API_KEY)")
    p.add_argument("--ocr-model", default=None, help="Stage 1 Vision OCR 모델명 (기본: OCR_MODEL / OPENAI_MODEL / gpt-4o)")
    p.add_argument("--solve-model", default=None, help="해설 없는 문항 자동 풀이 모델명 (기본: SOLVE_MODEL / IR_MODEL / OPENAI_MODEL / gpt-4o)")
    p.add_argument("--ir-model", default=None, help="Stage 2 3계층 IR 추출 모델명 (기본: IR_MODEL / OPENAI_MODEL / gpt-4o)")
    p.add_argument("--no-solve", action="store_true", help="해설 없는 문항의 자동 해설 생성 단계 생략 (또는 AUTO_SOLVE=false)")
    p.add_argument("--dpi", type=int, default=None, help="PDF 렌더링 해상도 DPI (기본: DPI / OCR_DPI / 180)")
    p.add_argument("--concurrency", type=int, default=None, help="최대 동시 API 요청 수 (기본: CONCURRENCY / 6)")
    p.add_argument("--pages", default=None, help="테스트용 페이지 범위 지정 (예: '2-5' 또는 '7')")
    p.add_argument("--resume", action="store_true", help="기존 JSONL에 저장된 페이지/문항을 건너뛰고 이어서 실행")
    p.add_argument("--skip-ocr", action="store_true", help="Stage 1 OCR을 생략하고 기존 .ocr.jsonl로 Stage 2만 실행")
    p.add_argument(
        "--include-notes",
        action="store_true",
        help="해설의 '문항 설계 및 의도/주의' 항목을 IR 추출 프롬프트에 포함 (기출 매칭 평가 시 오염 방지를 위해 기본 비활성)",
    )
    p.add_argument(
        "--no-json-object",
        action="store_true",
        help="response_format={'type':'json_object'} 미지원 호환 서버용 비활성화 플래그 (또는 NO_JSON_OBJECT=true)",
    )
    p.add_argument("--no-web", action="store_true", help="실시간 진행 상황 Web UI 서버 비활성화 (또는 WEB_UI=false)")
    p.add_argument("--web-host", default=None, help="Web UI 바인딩 호스트 (기본: WEB_HOST / 127.0.0.1)")
    p.add_argument("--web-port", type=int, default=None, help="Web UI 포트 (기본: WEB_PORT / 8765, 사용 중이면 자동 증가)")
    p.add_argument("--open-browser", action="store_true", help="실행 시 기본 브라우저로 Web UI 자동 열기 (또는 OPEN_BROWSER=true)")
    p.add_argument("--keep-web", action="store_true", help="파이프라인 완료 후에도 Ctrl+C까지 Web UI 서버 유지 (또는 KEEP_WEB=true)")
    return p


if __name__ == "__main__":
    parser = build_arg_parser()
    asyncio.run(main_async(parser.parse_args()))
