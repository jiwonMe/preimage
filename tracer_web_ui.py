#!/usr/bin/env python3
"""
White & Orange Web UI (Vercel / Linear / Toss / Danggn style + Pretendard + KaTeX + ztd-charts)
for trace_exam_pdf.py:
- Drag & Drop exam PDF upload to start source tracing
- Page 1 (/): Clean single-page question-by-question source tracing + LaTeX rendering
- Page 2 (/report): Dedicated Executive Summary Report page with ztd-charts visualizations
- Offline standalone HTML export for both pages
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional


TRACER_PHASES = (
    ("render", 1, "페이지 변환", "시험지 PDF를 이미지로 준비"),
    ("ocr", 2, "문항 판독", "시험지 문항·수식·선지 인식"),
    ("solve", 3, "해설 생성", "표준 풀이 자동 구성"),
    ("ir3", 4, "구조 분석", "개념·추론 단계·수식 지문 추출"),
    ("match", 5, "출처 대조", "부교재 인덱스 매칭 및 판정"),
    ("report", 6, "총평 & 리포트", "변형 분석·총평 리포트 작성"),
)


class ExamTracerMonitor:
    """Thread-safe state store & SSE broadcaster for end-to-end exam PDF tracing."""

    def __init__(self, max_logs: int = 200) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._version = 0
        self._stop_event = threading.Event()
        self._max_logs = max_logs
        self._log_seq = 0
        self._started_mono = time.monotonic()

        self._index_info: dict[str, Any] = {
            "backend": "local",
            "n_books": 0,
            "n_items": 0,
            "books": [],
            "upload_enabled": False,
        }
        self._history: list[dict[str, Any]] = []
        self._state: dict[str, Any] = self._make_empty_state(status="idle")
        self._cached_snapshot_json = self._serialize_locked()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _now_hms() -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _make_empty_state(self, status: str = "idle") -> dict[str, Any]:
        return {
            "status": status,  # idle | initializing | running | completed | failed
            "error": None,
            "started_at": self._now_iso(),
            "finished_at": None,
            "elapsed_sec": 0.0,
            "current_phase": None,
            "config": {},
            "outputs": {
                "ocr_jsonl": None,
                "ocr_saved": False,
                "solved_jsonl": None,
                "solved_saved": False,
                "ir_jsonl": None,
                "ir_saved": False,
                "matches_jsonl": None,
                "matches_saved": False,
                "report_md": None,
                "report_md_saved": False,
                "report_html": None,
                "report_html_saved": False,
                "executive_md": None,
                "executive_md_saved": False,
                "executive_html": None,
                "executive_html_saved": False,
            },
            "phases": {
                pid: {
                    "id": pid,
                    "index": idx,
                    "title": title,
                    "subtitle": subtitle,
                    "status": "waiting",
                    "total": 0,
                    "completed": 0,
                    "cached": 0,
                    "active": 0,
                    "failed": 0,
                    "message": "",
                    "started_at": None,
                    "finished_at": None,
                    "elapsed_sec": 0.0,
                    "_started_mono": None,
                }
                for pid, idx, title, subtitle in TRACER_PHASES
            },
            "ocr_pages": {},
            "items": {},
            "book_summary": [],
            "bayes_info": {},
            "executive_report": None,
            "exam_dna": None,
            "study_set": None,
            "study_status": "idle",  # idle | generating | ready | error
            "study_progress": {"completed": 0, "total": 0, "message": "", "error": None},
            "corpus": {
                "status": "idle",  # idle | indexing | ready | error
                "phase": "done",  # ocr | solve | ir3 | embed | ibf | store | done
                "message": "",
                "completed": 0,
                "total": 0,
                "error": None,
                "books": [],
                "n_books": 0,
                "n_items": 0,
                "enabled": False,
            },
            "logs": [],
        }

    def set_index_info(
        self,
        *,
        backend: str,
        n_books: int,
        n_items: int,
        books: list[str],
        upload_enabled: bool = True,
    ) -> None:
        with self._cond:
            self._index_info = {
                "backend": backend,
                "n_books": n_books,
                "n_items": n_items,
                "books": books,
                "upload_enabled": upload_enabled,
            }
            self._state["corpus"]["enabled"] = upload_enabled
            self._state["corpus"]["n_books"] = n_books
            self._state["corpus"]["n_items"] = n_items
            if n_items > 0 and self._state["corpus"]["status"] == "idle":
                self._state["corpus"]["status"] = "ready"
                self._state["corpus"]["message"] = f"교재 DB · {n_books}권 {n_items:,}문항"
            self._bump_locked()

    # ------------------------------------------------------------------
    # Textbook corpus (DB) state
    # ------------------------------------------------------------------

    def set_corpus_enabled(self, enabled: bool) -> None:
        with self._cond:
            self._state["corpus"]["enabled"] = enabled
            self._bump_locked()

    def set_corpus_books(self, books: list[dict[str, Any]]) -> None:
        with self._cond:
            self._state["corpus"]["books"] = books
            self._bump_locked()

    def update_corpus_book(self, book: dict[str, Any]) -> None:
        with self._cond:
            books = list(self._state["corpus"].get("books") or [])
            for i, b in enumerate(books):
                if b.get("stem") == book.get("stem"):
                    books[i] = book
                    break
            else:
                books.append(book)
            self._state["corpus"]["books"] = books
            if book.get("status") == "processing":
                self._state["corpus"]["status"] = "indexing"
            self._bump_locked()

    def set_corpus_state(
        self,
        status: str,
        phase: str,
        message: str = "",
        completed: int = 0,
        total: int = 0,
        error: Optional[str] = None,
    ) -> None:
        with self._cond:
            c = self._state["corpus"]
            c["status"] = status
            c["phase"] = phase
            c["message"] = message
            c["completed"] = int(completed)
            c["total"] = int(total)
            c["error"] = error
            self._bump_locked()

    def apply_index_info(self, index_info: dict[str, Any]) -> None:
        with self._cond:
            self._index_info.update(
                {
                    "backend": index_info.get("backend", self._index_info.get("backend", "local")),
                    "n_books": int(index_info.get("n_books", 0)),
                    "n_items": int(index_info.get("n_items", 0)),
                    "books": list(index_info.get("books") or []),
                }
            )
            c = self._state["corpus"]
            c["n_books"] = int(index_info.get("n_books", 0))
            c["n_items"] = int(index_info.get("n_items", 0))
            self._bump_locked()

    def set_history(self, history: list[dict[str, Any]]) -> None:
        with self._cond:
            self._history = history
            self._bump_locked()

    def set_executive_report(self, report: Optional[dict[str, Any]]) -> None:
        with self._cond:
            self._state["executive_report"] = report
            self._bump_locked()

    def set_exam_dna(self, dna: Optional[dict[str, Any]]) -> None:
        with self._cond:
            self._state["exam_dna"] = dna
            self._bump_locked()

    def start_study_generation(self, total: int, message: str = "출제 설계 DNA 분석 중...") -> None:
        with self._cond:
            self._state["study_status"] = "generating"
            self._state["study_progress"] = {
                "completed": 0,
                "total": total,
                "message": message,
                "error": None,
            }
            existing_dna = self._state.get("exam_dna")
            self._state["study_set"] = {
                "exam_name": (self._state.get("config") or {}).get("exam_name", "시험지"),
                "generated_at": self._now_iso(),
                "options": {},
                "dna": existing_dna,
                "problems": [],
            }
            self._bump_locked()

    def update_study_progress(self, completed: int, total: int, message: str) -> None:
        with self._cond:
            self._state["study_progress"] = {
                "completed": completed,
                "total": total,
                "message": message,
                "error": None,
            }
            self._bump_locked()

    def add_study_problem(self, problem: dict[str, Any]) -> None:
        with self._cond:
            ss = self._state.get("study_set")
            if ss is None:
                ss = {
                    "exam_name": (self._state.get("config") or {}).get("exam_name", "시험지"),
                    "generated_at": self._now_iso(),
                    "options": {},
                    "dna": self._state.get("exam_dna"),
                    "problems": [],
                }
                self._state["study_set"] = ss
            probs = [p for p in ss.get("problems", []) if p.get("problem_id") != problem.get("problem_id")]
            probs.append(problem)
            probs.sort(key=lambda x: x.get("order", 0))
            ss["problems"] = probs
            self._bump_locked()

    def finish_study_generation(
        self,
        study_set: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._cond:
            if error:
                self._state["study_status"] = "error"
                self._state["study_progress"]["error"] = error
                self._state["study_progress"]["message"] = f"생성 실패: {error}"
            else:
                if study_set is not None:
                    self._state["study_set"] = study_set
                    if study_set.get("dna"):
                        self._state["exam_dna"] = study_set["dna"]
                self._state["study_status"] = "ready"
                tot = len((self._state.get("study_set") or {}).get("problems") or [])
                self._state["study_progress"] = {
                    "completed": tot,
                    "total": tot,
                    "message": f"예상 변형 {tot}문항 생성 완료",
                    "error": None,
                }
            self._bump_locked()

    @property
    def is_study_generating(self) -> bool:
        with self._lock:
            return self._state["study_status"] == "generating"

    def reset_for_run(self, config: dict[str, Any], outputs: dict[str, Optional[str]]) -> None:
        with self._cond:
            self._started_mono = time.monotonic()
            self._log_seq = 0
            self._state = self._make_empty_state(status="running")
            self._state["config"] = config
            for k, v in outputs.items():
                if k in self._state["outputs"]:
                    self._state["outputs"][k] = v
            self._bump_locked()

    def load_snapshot(self, snapshot: dict[str, Any]) -> None:
        with self._cond:
            if self._state["status"] == "running":
                raise RuntimeError("분석이 진행 중일 때는 다른 리포트를 불러올 수 없습니다.")
            st = self._make_empty_state(status=snapshot.get("status", "completed"))
            st["error"] = snapshot.get("error")
            st["started_at"] = snapshot.get("started_at")
            st["finished_at"] = snapshot.get("finished_at")
            st["elapsed_sec"] = snapshot.get("elapsed_sec", 0.0)
            st["current_phase"] = snapshot.get("current_phase")
            st["config"] = snapshot.get("config", {})
            st["outputs"].update(snapshot.get("outputs", {}))
            for ph in snapshot.get("phases", []):
                pid = ph.get("id")
                if pid in st["phases"]:
                    st["phases"][pid].update(ph)
                    st["phases"][pid]["_started_mono"] = None
            for pg in snapshot.get("ocr_pages", []):
                st["ocr_pages"][str(pg["page_num"])] = pg
            for idx, it in enumerate(snapshot.get("items", [])):
                item_copy = dict(it)
                item_copy.setdefault("order", idx)
                st["items"][item_copy["item_key"]] = item_copy
            st["book_summary"] = snapshot.get("book_summary", [])
            st["bayes_info"] = snapshot.get("bayes_info", {})
            st["executive_report"] = snapshot.get("executive_report")
            st["exam_dna"] = snapshot.get("exam_dna")
            st["study_set"] = snapshot.get("study_set")
            if st["study_set"] and (st["study_set"].get("problems") or []):
                st["study_status"] = "ready"
            st["logs"] = snapshot.get("logs", [])
            self._state = st
            self._bump_locked()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._state["status"] in ("initializing", "running")

    def _build_snapshot_dict_locked(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        phases_out = []
        for pid, _, _, _ in TRACER_PHASES:
            p = dict(self._state["phases"][pid])
            start_m = p.pop("_started_mono", None)
            if p["status"] == "running" and start_m is not None:
                p["elapsed_sec"] = round(now_mono - start_m, 2)
            phases_out.append(p)

        ocr_list = sorted(self._state["ocr_pages"].values(), key=lambda x: x["page_num"])
        items_list = sorted(self._state["items"].values(), key=lambda x: x["order"])

        if self._state["status"] in ("idle", "completed", "failed"):
            elapsed = self._state["elapsed_sec"]
        else:
            elapsed = round(now_mono - self._started_mono, 2)

        return {
            "version": self._version,
            "status": self._state["status"],
            "error": self._state["error"],
            "started_at": self._state["started_at"],
            "finished_at": self._state["finished_at"],
            "elapsed_sec": elapsed,
            "current_phase": self._state["current_phase"],
            "config": self._state["config"],
            "index_info": self._index_info,
            "history": self._history,
            "outputs": self._state["outputs"],
            "phases": phases_out,
            "ocr_pages": ocr_list,
            "items": items_list,
            "book_summary": self._state["book_summary"],
            "bayes_info": self._state["bayes_info"],
            "executive_report": self._state["executive_report"],
            "exam_dna": self._state["exam_dna"],
            "study_set": self._state["study_set"],
            "study_status": self._state["study_status"],
            "study_progress": self._state["study_progress"],
            "corpus": self._state["corpus"],
            "logs": self._state["logs"],
        }

    def _serialize_locked(self) -> str:
        return json.dumps(self._build_snapshot_dict_locked(), ensure_ascii=False)

    def _bump_locked(self) -> None:
        self._version += 1
        self._cached_snapshot_json = self._serialize_locked()
        self._cond.notify_all()

    def get_snapshot_dict(self) -> dict[str, Any]:
        with self._lock:
            return self._build_snapshot_dict_locked()

    def get_snapshot_json(self) -> str:
        with self._lock:
            return self._serialize_locked()

    def wait_for_update(self, last_version: int, timeout: float = 15.0) -> tuple[int, Optional[str]]:
        with self._cond:
            if self._stop_event.is_set():
                return self._version, None
            if self._version <= last_version:
                self._cond.wait(timeout=timeout)
            if self._stop_event.is_set():
                return self._version, None
            if self._version > last_version:
                return self._version, self._cached_snapshot_json
            return self._version, None

    def signal_stop(self) -> None:
        with self._cond:
            self._stop_event.set()
            self._cond.notify_all()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    # ------------------------------------------------------------------
    # Lifecycle & Phase management
    # ------------------------------------------------------------------

    def set_config(self, config: dict[str, Any], outputs: dict[str, Optional[str]]) -> None:
        self.reset_for_run(config, outputs)

    def log(self, message: str, level: str = "info", phase: Optional[str] = None) -> None:
        with self._cond:
            self._log_seq += 1
            entry = {
                "seq": self._log_seq,
                "time": self._now_hms(),
                "level": level,
                "phase": phase or self._state["current_phase"] or "system",
                "message": message,
            }
            self._state["logs"].append(entry)
            if len(self._state["logs"]) > self._max_logs:
                self._state["logs"] = self._state["logs"][-self._max_logs :]
            self._bump_locked()

    def start_phase(self, phase: str, total: int = 0, cached: int = 0, message: str = "") -> None:
        with self._cond:
            p = self._state["phases"][phase]
            p["status"] = "running"
            p["total"] = total
            p["completed"] = cached
            p["cached"] = cached
            p["active"] = 0
            p["failed"] = 0
            p["message"] = message
            p["started_at"] = self._now_hms()
            p["finished_at"] = None
            p["_started_mono"] = time.monotonic()
            self._state["current_phase"] = phase
            self._bump_locked()

    def update_phase(
        self,
        phase: str,
        *,
        total: Optional[int] = None,
        completed: Optional[int] = None,
        cached: Optional[int] = None,
        active: Optional[int] = None,
        failed: Optional[int] = None,
        message: Optional[str] = None,
    ) -> None:
        with self._cond:
            p = self._state["phases"][phase]
            if total is not None:
                p["total"] = total
            if completed is not None:
                p["completed"] = completed
            if cached is not None:
                p["cached"] = cached
            if active is not None:
                p["active"] = active
            if failed is not None:
                p["failed"] = failed
            if message is not None:
                p["message"] = message
            self._bump_locked()

    def finish_phase(self, phase: str, status: str = "done", message: str = "") -> None:
        with self._cond:
            p = self._state["phases"][phase]
            p["status"] = status
            p["active"] = 0
            if message:
                p["message"] = message
            p["finished_at"] = self._now_hms()
            start_m = p.get("_started_mono")
            if start_m is not None:
                p["elapsed_sec"] = round(time.monotonic() - start_m, 2)
            self._bump_locked()

    def skip_phase(self, phase: str, message: str = "생략됨") -> None:
        with self._cond:
            p = self._state["phases"][phase]
            p["status"] = "skipped"
            p["message"] = message
            p["finished_at"] = self._now_hms()
            self._bump_locked()

    def mark_output_saved(self, key: str) -> None:
        with self._cond:
            flag = f"{key}_saved"
            if flag in self._state["outputs"]:
                self._state["outputs"][flag] = True
            self._bump_locked()

    def finish_pipeline(self, success: bool = True, error: Optional[str] = None) -> None:
        with self._cond:
            self._state["status"] = "completed" if success else "failed"
            self._state["error"] = error
            self._state["finished_at"] = self._now_iso()
            self._state["elapsed_sec"] = round(time.monotonic() - self._started_mono, 2)
            if not success and self._state["current_phase"]:
                cur = self._state["phases"][self._state["current_phase"]]
                if cur["status"] == "running":
                    cur["status"] = "error"
                    cur["active"] = 0
                    cur["finished_at"] = self._now_hms()
                    if cur.get("_started_mono") is not None:
                        cur["elapsed_sec"] = round(time.monotonic() - cur["_started_mono"], 2)
            self._bump_locked()

    def init_ocr_pages(self, page_nums: list[int], cached_pages: dict[int, dict[str, Any]]) -> None:
        with self._cond:
            for p in page_nums:
                if p in cached_pages:
                    info = cached_pages[p]
                    self._state["ocr_pages"][str(p)] = {
                        "page_num": p,
                        "status": "cached",
                        "page_type": info.get("page_type"),
                        "items_count": info.get("items_count", 0),
                        "item_keys": info.get("item_keys", []),
                    }
                else:
                    self._state["ocr_pages"][str(p)] = {
                        "page_num": p,
                        "status": "pending",
                        "page_type": None,
                        "items_count": 0,
                        "item_keys": [],
                    }
            self._recompute_ocr_locked()
            self._bump_locked()

    def update_ocr_page(
        self,
        page_num: int,
        status: str,
        *,
        page_type: Optional[str] = None,
        items_count: Optional[int] = None,
        item_keys: Optional[list[str]] = None,
    ) -> None:
        with self._cond:
            rec = self._state["ocr_pages"].setdefault(
                str(page_num),
                {"page_num": page_num, "status": status, "page_type": None, "items_count": 0, "item_keys": []},
            )
            rec["status"] = status
            if page_type is not None:
                rec["page_type"] = page_type
            if items_count is not None:
                rec["items_count"] = items_count
            if item_keys is not None:
                rec["item_keys"] = item_keys
            self._recompute_ocr_locked()
            self._bump_locked()

    def _recompute_ocr_locked(self) -> None:
        pages = self._state["ocr_pages"].values()
        p = self._state["phases"]["ocr"]
        p["total"] = len(pages)
        p["cached"] = sum(1 for x in pages if x["status"] == "cached")
        p["completed"] = sum(1 for x in pages if x["status"] in ("done", "cached"))
        p["active"] = sum(1 for x in pages if x["status"] in ("running", "retrying"))
        p["failed"] = sum(1 for x in pages if x["status"] == "error")

    def register_items(self, items: list[dict[str, Any]]) -> None:
        with self._cond:
            self._state["items"].clear()
            for idx, it in enumerate(items):
                key = it["item_key"]
                self._state["items"][key] = {
                    "order": idx,
                    "item_key": key,
                    "section": it.get("section"),
                    "problem_number": it.get("problem_number"),
                    "pages": it.get("pages", []),
                    "problem_text": it.get("problem_text", ""),
                    "choices": it.get("choices", []),
                    "answer": it.get("answer"),
                    "solution_text": it.get("solution_text", ""),
                    "solution_generated": bool(it.get("solution_generated", False)),
                    "figure_description": it.get("figure_description"),
                    "stage": "merged",
                    "domain": it.get("domain"),
                    "canonical_summary": it.get("canonical_summary"),
                    "verdict": None,
                    "confidence": None,
                    "surface_inheritance": None,
                    "logic_preservation": None,
                    "avg_ibf": None,
                    "cross_book_margin": None,
                    "bayesian_applied": False,
                    "combo_gain": 0.0,
                    "is_anchor": False,
                    "primary_sources": [],
                    "source_details": [],
                    "top_candidates": [],
                    "step_alignments": [],
                    "transformation_diff": None,
                    "error": None,
                }
            self._bump_locked()

    def update_item(self, item_key: str, **fields: Any) -> None:
        with self._cond:
            rec = self._state["items"].get(item_key)
            if rec is None:
                return
            rec.update(fields)
            self._recompute_book_summary_locked()
            self._bump_locked()

    def set_bayes_info(self, info: dict[str, Any]) -> None:
        with self._cond:
            self._state["bayes_info"] = info
            self._bump_locked()

    def _recompute_book_summary_locked(self) -> None:
        counts: dict[str, int] = {}
        matched_total = 0
        for it in self._state["items"].values():
            if it["verdict"] in ("SINGLE_SOURCE", "MULTI_SOURCE_COMBO") and it["primary_sources"]:
                matched_total += 1
                seen = set()
                for src in it["primary_sources"]:
                    doc_id = src["doc_id"]
                    if doc_id not in seen:
                        seen.add(doc_id)
                        counts[doc_id] = counts.get(doc_id, 0) + 1
        total_items = max(1, len(self._state["items"]))
        self._state["book_summary"] = [
            {
                "doc_id": doc_id,
                "count": cnt,
                "pct_of_exam": round((cnt / total_items) * 100.0, 1),
                "pct_of_matched": round((cnt / max(1, matched_total)) * 100.0, 1),
            }
            for doc_id, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]


# =============================================================================
# Interactive Web Server (/, /report, /api/state, /api/events, /api/upload)
# =============================================================================

class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _sanitize_upload_filename(raw_name: str) -> str:
    decoded = urllib.parse.unquote(raw_name or "exam.pdf")
    base = Path(decoded).name
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip()
    if not cleaned:
        cleaned = "exam.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned


class ExamTracerWebServer:
    """Stdlib HTTP server supporting /, /report, SSE live updates, PDF upload, and history."""

    MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB

    def __init__(
        self,
        monitor: ExamTracerMonitor,
        host: str = "127.0.0.1",
        port: int = 8765,
        upload_dir: Optional[Path] = None,
        on_upload: Optional[Callable[[Path, dict[str, Any]], None]] = None,
        on_load_history: Optional[Callable[[str], None]] = None,
        on_generate_study: Optional[Callable[[dict[str, Any]], None]] = None,
        on_corpus_upload: Optional[Callable[[Path, dict[str, Any]], None]] = None,
        on_corpus_reset: Optional[Callable[[], None]] = None,
    ) -> None:
        self.monitor = monitor
        self.host = host
        self.requested_port = port
        self.port = port
        self.upload_dir = upload_dir
        self.on_upload = on_upload
        self.on_load_history = on_load_history
        self.on_generate_study = on_generate_study
        self.on_corpus_upload = on_corpus_upload
        self.on_corpus_reset = on_corpus_reset
        self._server: Optional[_QuietThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, open_browser: bool = False) -> str:
        monitor = self.monitor
        upload_dir = self.upload_dir
        on_upload = self.on_upload
        on_load_history = self.on_load_history
        on_generate_study = self.on_generate_study
        on_corpus_upload = self.on_corpus_upload
        on_corpus_reset = self.on_corpus_reset
        max_bytes = self.MAX_UPLOAD_BYTES

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self._send_bytes(body, "application/json; charset=utf-8", status=status)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path

                if path in ("/", "/index.html"):
                    html = _inject_initial_page(TRACER_DASHBOARD_HTML, default_page="items")
                    self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if path in ("/report", "/report/"):
                    html = _inject_initial_page(TRACER_DASHBOARD_HTML, default_page="report")
                    self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if path in ("/study", "/study/"):
                    html = _inject_initial_page(TRACER_DASHBOARD_HTML, default_page="study")
                    self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if path in ("/corpus", "/corpus/"):
                    html = _inject_initial_page(TRACER_DASHBOARD_HTML, default_page="corpus")
                    self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if path == "/api/state":
                    data = monitor.get_snapshot_json().encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return

                if path == "/api/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    try:
                        initial = monitor.get_snapshot_json()
                        last_ver = json.loads(initial).get("version", 0)
                        self.wfile.write(f"data: {initial}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        while not monitor.is_stopped:
                            ver, payload = monitor.wait_for_update(last_ver, timeout=10.0)
                            if monitor.is_stopped:
                                break
                            if payload is not None:
                                last_ver = ver
                                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            else:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
                query = urllib.parse.parse_qs(parsed.query)

                if path == "/api/upload":
                    if on_upload is None or upload_dir is None:
                        self._send_json({"error": "업로드 기능이 비활성화되어 있습니다."}, status=HTTPStatus.BAD_REQUEST)
                        return
                    if monitor.is_running:
                        self._send_json(
                            {"error": "현재 다른 시험지를 분석 중입니다. 완료 후 다시 시도해 주세요."},
                            status=HTTPStatus.CONFLICT,
                        )
                        return

                    try:
                        content_length = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        content_length = 0
                    if content_length <= 0:
                        self._send_json({"error": "업로드된 파일이 비어 있습니다."}, status=HTTPStatus.BAD_REQUEST)
                        return
                    if content_length > max_bytes:
                        self._send_json({"error": "파일 크기가 너무 큽니다 (최대 250MB)."}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                        return

                    filename = _sanitize_upload_filename(self.headers.get("X-File-Name", "exam.pdf"))
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    dest = upload_dir / filename

                    remaining = content_length
                    header_buf = b""
                    with dest.open("wb") as f:
                        while remaining > 0:
                            chunk = self.rfile.read(min(65536, remaining))
                            if not chunk:
                                break
                            if len(header_buf) < 8:
                                header_buf += chunk[: 8 - len(header_buf)]
                            f.write(chunk)
                            remaining -= len(chunk)

                    if not header_buf.startswith(b"%PDF"):
                        try:
                            dest.unlink()
                        except OSError:
                            pass
                        self._send_json({"error": "유효한 PDF 파일이 아닙니다."}, status=HTTPStatus.BAD_REQUEST)
                        return

                    opts = {
                        "with_diff": query.get("with_diff", ["1"])[0].lower() not in ("0", "false", "no"),
                        "resume": query.get("resume", ["1"])[0].lower() not in ("0", "false", "no"),
                        "pages": (query.get("pages", [""])[0] or "").strip() or None,
                    }

                    try:
                        on_upload(dest, opts)
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                        return

                    self._send_json({"ok": True, "filename": filename}, status=HTTPStatus.ACCEPTED)
                    return

                if path == "/api/history/load":
                    if on_load_history is None:
                        self._send_json({"error": "히스토리 로드가 비활성화되어 있습니다."}, status=HTTPStatus.BAD_REQUEST)
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(length) if length > 0 else b"{}"
                        body = json.loads(raw.decode("utf-8"))
                        report_id = str(body.get("id", "")).strip()
                        if not report_id:
                            raise ValueError("리포트 ID가 필요합니다.")
                        on_load_history(report_id)
                        self._send_json({"ok": True})
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return

                if path in ("/api/corpus/upload", "/api/corpus/reset", "/api/study/generate"):
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(length) if length > 0 else b"{}"
                        body = json.loads(raw.decode("utf-8")) if raw else {}
                    except Exception:
                        body = {}

                    if path == "/api/corpus/upload":
                        if on_corpus_upload is None or upload_dir is None:
                            self._send_json({"error": "교재 업로드가 비활성화되어 있습니다."}, status=HTTPStatus.BAD_REQUEST)
                            return
                        if monitor.is_running:
                            self._send_json(
                                {"error": "시험지 분석 중에는 교재 DB를 변경할 수 없습니다."},
                                status=HTTPStatus.CONFLICT,
                            )
                            return
                        if length <= 0:
                            self._send_json({"error": "업로드된 파일이 비어 있습니다."}, status=HTTPStatus.BAD_REQUEST)
                            return
                        if length > max_bytes:
                            self._send_json({"error": "파일 크기가 너무 큽니다 (최대 250MB)."}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                            return

                        filename = _sanitize_upload_filename(self.headers.get("X-File-Name", "textbook.pdf"))
                        corpus_upload_dir = upload_dir / "corpus"
                        corpus_upload_dir.mkdir(parents=True, exist_ok=True)
                        dest = corpus_upload_dir / filename

                        header_buf = b""
                        with dest.open("wb") as f:
                            f.write(raw)
                            header_buf = raw[:8]

                        if not header_buf.startswith(b"%PDF"):
                            try:
                                dest.unlink()
                            except OSError:
                                pass
                            self._send_json({"error": "유효한 PDF 파일이 아닙니다."}, status=HTTPStatus.BAD_REQUEST)
                            return

                        try:
                            on_corpus_upload(dest, {})
                        except Exception as exc:
                            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                            return
                        self._send_json({"ok": True, "filename": filename}, status=HTTPStatus.ACCEPTED)
                        return

                    if path == "/api/corpus/reset":
                        if on_corpus_reset is None:
                            self._send_json({"error": "교재 DB 초기화가 비활성화되어 있습니다."}, status=HTTPStatus.BAD_REQUEST)
                            return
                        if monitor.is_running:
                            self._send_json({"error": "시험지 분석 중에는 초기화할 수 없습니다."}, status=HTTPStatus.CONFLICT)
                            return
                        try:
                            on_corpus_reset()
                        except Exception as exc:
                            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                            return
                        self._send_json({"ok": True}, status=HTTPStatus.OK)
                        return

                    if path == "/api/study/generate":
                        if on_generate_study is None:
                            self._send_json({"error": "변형 문제 생성 기능이 비활성화되어 있습니다."}, status=HTTPStatus.BAD_REQUEST)
                            return
                        if monitor.is_running or monitor.is_study_generating:
                            self._send_json(
                                {"error": "현재 다른 작업이 진행 중입니다. 잠시 후 다시 시도해 주세요."},
                                status=HTTPStatus.CONFLICT,
                            )
                            return
                        try:
                            on_generate_study(body if isinstance(body, dict) else {})
                            self._send_json({"ok": True}, status=HTTPStatus.ACCEPTED)
                        except Exception as exc:
                            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                        return

                    self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        server = self._bind_server(Handler)
        self._server = server
        self.port = int(server.server_address[1])
        self._thread = threading.Thread(target=server.serve_forever, name="exam-tracer-web-ui", daemon=True)
        self._thread.start()

        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        url = f"http://{display_host}:{self.port}"
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        return url

    def _bind_server(self, handler_cls: type[BaseHTTPRequestHandler]) -> _QuietThreadingHTTPServer:
        ports = list(range(self.requested_port, self.requested_port + 20)) + [0]
        last_exc: Optional[Exception] = None
        for candidate in ports:
            try:
                return _QuietThreadingHTTPServer((self.host, candidate), handler_cls)
            except OSError as exc:
                last_exc = exc
                continue
        raise RuntimeError(f"웹 UI 포트를 바인딩할 수 없습니다: {last_exc}")

    def stop(self) -> None:
        self.monitor.signal_stop()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def create_tracer_web_server(
    monitor: ExamTracerMonitor,
    host: str = "127.0.0.1",
    port: int = 8765,
    upload_dir: Optional[Path] = None,
    on_upload: Optional[Callable[[Path, dict[str, Any]], None]] = None,
    on_load_history: Optional[Callable[[str], None]] = None,
    on_generate_study: Optional[Callable[[dict[str, Any]], None]] = None,
    on_corpus_upload: Optional[Callable[[Path, dict[str, Any]], None]] = None,
    on_corpus_reset: Optional[Callable[[], None]] = None,
) -> ExamTracerWebServer:
    return ExamTracerWebServer(
        monitor=monitor,
        host=host,
        port=port,
        upload_dir=upload_dir,
        on_upload=on_upload,
        on_load_history=on_load_history,
        on_generate_study=on_generate_study,
        on_corpus_upload=on_corpus_upload,
        on_corpus_reset=on_corpus_reset,
    )


def _inject_initial_page(html: str, default_page: str = "items") -> str:
    return html.replace("/*__DEFAULT_PAGE__*/", f'window.__DEFAULT_PAGE__ = "{default_page}";')


def render_standalone_html_report(snapshot_dict: dict[str, Any], default_page: str = "items") -> str:
    """Embed final state snapshot into the interactive report HTML for offline viewing."""
    clean = dict(snapshot_dict)
    clean["history"] = []
    idx_info = dict(clean.get("index_info") or {})
    idx_info["upload_enabled"] = False
    clean["index_info"] = idx_info
    safe_json = json.dumps(clean, ensure_ascii=False).replace("</", "<\\/")
    html = _inject_initial_page(TRACER_DASHBOARD_HTML, default_page=default_page)
    return html.replace("/*__STANDALONE_STATE__*/", f"window.__INITIAL_STATE__ = {safe_json};")


# =============================================================================
# White & Orange Design System + ztd-charts + KaTeX + Executive Report Page
# =============================================================================

TRACER_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Preimage — 시험지 출처 분석</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
<style>
  :root {
    --bg: #ffffff;
    --bg-subtle: #fafafa;
    --surface: #ffffff;
    --surface-hover: #f9fafb;
    --surface-muted: #f4f5f7;
    --border: #eaecef;
    --border-strong: #d5d9e2;

    --ink: #111827;
    --ink-2: #4e5968;
    --ink-3: #8b95a1;

    --orange: #ff6f0f;
    --orange-hover: #ea5e00;
    --orange-soft: #fff5ee;
    --orange-border: #ffd8be;
    --orange-ink: #c94c00;

    --amber-soft: #fffbeb;
    --amber-ink: #b45309;
    --amber-border: #fde68a;

    --danger: #e5484d;
    --danger-soft: #fff1f2;
    --danger-border: #fecdd3;

    --radius-sm: 8px;
    --radius: 14px;
    --radius-lg: 20px;

    --sans: "Pretendard Variable", Pretendard, -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;

    /* ztd-charts Light + Danggn Orange token overrides */
    --ztd-bg: #ffffff;
    --ztd-panel: #ffffff;
    --ztd-ink: #111827;
    --ztd-muted: #4e5968;
    --ztd-dim: #d5d9e2;
    --ztd-accent: #ff6f0f;
    --ztd-accent-text: #c94c00;
    --ztd-accent2: #111827;
    --ztd-accent3: #f59e0b;
    --ztd-font: "Pretendard Variable", Pretendard, -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg-subtle);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.55;
    letter-spacing: -0.012em;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
  }

  button, input, select { font-family: inherit; }

  /* Sticky Vercel / Linear Top Nav */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1140px;
    margin: 0 auto;
    height: 58px;
    padding: 0 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }
  .brand-group {
    display: flex;
    align-items: center;
    gap: 16px;
    min-width: 0;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    text-decoration: none;
    color: inherit;
    flex: none;
  }
  .brand-mark {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: var(--orange);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #fff;
  }
  .brand-name {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.025em;
  }

  /* Page Switcher Tabs (문항별 출처 | 총평 리포트) */
  .nav-tabs {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px;
    border-radius: 9px;
    background: var(--surface-muted);
  }
  .nav-tab {
    border: none;
    background: transparent;
    color: var(--ink-2);
    font-size: 13px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 7px;
    cursor: pointer;
    transition: background 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
    white-space: nowrap;
  }
  .nav-tab:hover { color: var(--ink); }
  .nav-tab.active {
    background: var(--surface);
    color: var(--ink);
    box-shadow: 0 1px 2px rgba(17, 24, 39, 0.06);
  }
  .nav-tab.active::before {
    content: "";
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--orange);
    margin-right: 6px;
    vertical-align: 1px;
  }

  .topbar-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex: none;
  }
  .history-select {
    appearance: none;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 6px 28px 6px 10px;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink-2);
    cursor: pointer;
    max-width: 190px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%238b95a1' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 9px center;
  }
  .history-select:hover { border-color: var(--border-strong); color: var(--ink); }

  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    height: 34px;
    padding: 0 13px;
    border-radius: var(--radius-sm);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    transition: background 0.14s ease, border-color 0.14s ease, transform 0.08s ease;
    white-space: nowrap;
  }
  .btn:hover { background: var(--surface-hover); border-color: var(--border-strong); }
  .btn:active { transform: translateY(0.5px); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary {
    background: var(--orange);
    border-color: var(--orange);
    color: #ffffff;
  }
  .btn-primary:hover { background: var(--orange-hover); border-color: var(--orange-hover); }

  .corpus-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 28px;
    padding: 0 10px;
    border-radius: 999px;
    background: var(--surface-muted);
    color: var(--ink-2);
    font-size: 12px;
    font-weight: 500;
  }
  .corpus-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--orange); }

  /* Page Container */
  .page {
    max-width: 1140px;
    margin: 0 auto;
    padding: 28px 24px 72px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }

  /* Global Drag-Over Overlay */
  .drag-overlay {
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(6px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .drag-overlay.visible { display: flex; }
  .drag-overlay-box {
    width: 100%;
    max-width: 520px;
    padding: 48px 32px;
    border-radius: var(--radius-lg);
    border: 2px dashed var(--orange);
    background: var(--orange-soft);
    text-align: center;
  }
  .drag-overlay-box h2 { margin: 12px 0 6px; font-size: 20px; font-weight: 700; letter-spacing: -0.025em; }
  .drag-overlay-box p { margin: 0; color: var(--ink-2); font-size: 14px; }

  /* Error Banner */
  .error-banner {
    display: none;
    padding: 13px 16px;
    border-radius: var(--radius);
    background: var(--danger-soft);
    border: 1px solid var(--danger-border);
    color: var(--danger);
    font-size: 13.5px;
    font-weight: 500;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .error-banner.visible { display: flex; }

  /* Upload Hero */
  .upload-wrap {
    max-width: 660px;
    width: 100%;
    margin: 44px auto 24px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 24px;
  }
  .upload-hero-title {
    margin: 0;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.28;
  }
  .upload-hero-title span { color: var(--orange); }
  .upload-hero-sub { margin: 8px 0 0; font-size: 15px; color: var(--ink-2); }
  .dropzone {
    width: 100%;
    background: var(--surface);
    border: 1.5px dashed var(--border-strong);
    border-radius: var(--radius-lg);
    padding: 44px 28px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 14px;
    cursor: pointer;
    transition: border-color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--orange);
    background: var(--orange-soft);
    box-shadow: 0 0 0 4px rgba(255, 111, 15, 0.08);
  }
  .drop-icon {
    width: 52px;
    height: 52px;
    border-radius: 14px;
    background: var(--orange-soft);
    border: 1px solid var(--orange-border);
    color: var(--orange);
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .drop-title { font-size: 16px; font-weight: 650; letter-spacing: -0.02em; }
  .drop-desc { font-size: 13px; color: var(--ink-3); margin-top: -8px; }
  .upload-options {
    width: 100%;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 16px;
    padding: 12px 16px;
    border-radius: var(--radius);
    background: var(--surface);
    border: 1px solid var(--border);
    font-size: 13px;
    color: var(--ink-2);
  }
  .opt-check { display: inline-flex; align-items: center; gap: 7px; cursor: pointer; user-select: none; }
  .opt-check input { accent-color: var(--orange); width: 15px; height: 15px; cursor: pointer; }
  .opt-input {
    width: 96px; height: 28px; padding: 0 9px;
    border-radius: 6px; border: 1px solid var(--border-strong);
    background: var(--bg-subtle); font-size: 12.5px; color: var(--ink); outline: none;
  }
  .opt-input:focus { border-color: var(--orange); background: #fff; }
  .indexed-books-note { display: flex; flex-wrap: wrap; justify-content: center; gap: 6px; }
  .book-chip {
    font-size: 12px; color: var(--ink-2); background: var(--surface);
    border: 1px solid var(--border); border-radius: 999px; padding: 4px 11px;
  }

  /* Calm Live Progress Card */
  .progress-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .progress-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .progress-title-wrap { display: flex; align-items: center; gap: 10px; }
  .spinner {
    width: 16px; height: 16px; border-radius: 50%;
    border: 2px solid var(--orange-border); border-top-color: var(--orange);
    animation: spin 0.8s linear infinite; flex: none;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .progress-title { font-size: 15.5px; font-weight: 700; letter-spacing: -0.02em; }
  .progress-meta { font-size: 13px; color: var(--ink-3); font-variant-numeric: tabular-nums; }
  .bar-track { width: 100%; height: 6px; border-radius: 999px; background: var(--surface-muted); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; background: var(--orange); transition: width 0.3s cubic-bezier(0.22, 1, 0.36, 1); }
  .step-crumbs { display: flex; flex-wrap: wrap; gap: 6px; }
  .crumb {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 500;
    color: var(--ink-3); background: var(--surface-muted); font-variant-numeric: tabular-nums;
  }
  .crumb.active { background: var(--orange-soft); color: var(--orange-ink); font-weight: 650; }
  .crumb.done { background: var(--surface); border: 1px solid var(--border); color: var(--ink-2); }
  .crumb-dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; opacity: 0.45; }
  .crumb.active .crumb-dot, .crumb.done .crumb-dot { opacity: 1; background: var(--orange); }

  /* Summary Card (Items Page) */
  .summary-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .summary-top { display: flex; align-items: flex-end; justify-content: space-between; gap: 20px; flex-wrap: wrap; }
  .summary-heading { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  .summary-eyebrow { font-size: 12px; font-weight: 650; color: var(--orange); }
  .summary-title { margin: 0; font-size: 21px; font-weight: 700; letter-spacing: -0.03em; }
  .summary-headline { margin: 4px 0 0; font-size: 14px; color: var(--ink-2); max-width: 620px; }

  .metrics-grid { display: flex; flex-wrap: wrap; gap: 10px; }
  .metric-box {
    min-width: 112px; padding: 10px 14px; border-radius: 12px;
    background: var(--bg-subtle); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 2px;
  }
  .metric-box.highlight { background: var(--orange-soft); border-color: var(--orange-border); }
  .metric-label { font-size: 11.5px; font-weight: 500; color: var(--ink-2); }
  .metric-val { font-size: 20px; font-weight: 750; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; line-height: 1.2; }
  .metric-box.highlight .metric-val { color: var(--orange); }
  .metric-sub { font-size: 11.5px; color: var(--ink-3); font-variant-numeric: tabular-nums; }

  /* ztd-charts Mount Containers */
  .ztd-strip {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }
  @media (max-width: 820px) { .ztd-strip { grid-template-columns: 1fr; } }
  .ztd-chart-slot {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    overflow: hidden;
    min-height: 220px;
  }
  /* Harmonize ztd-charts ChartCard borders with our Vercel/Linear card system */
  .ztd-chart-slot > div { border: none !important; border-radius: 0 !important; box-shadow: none !important; }

  /* Toolbar & Question List */
  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .filter-pills {
    display: inline-flex; flex-wrap: wrap; gap: 4px; padding: 4px;
    border-radius: 10px; background: var(--surface); border: 1px solid var(--border);
  }
  .filter-pill {
    border: none; background: transparent; color: var(--ink-2);
    font-size: 12.5px; font-weight: 600; padding: 5px 11px; border-radius: 7px;
    cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
    font-variant-numeric: tabular-nums;
  }
  .filter-pill:hover { background: var(--surface-muted); color: var(--ink); }
  .filter-pill.active { background: var(--ink); color: #ffffff; }
  .filter-pill .pill-num { opacity: 0.72; font-weight: 500; }

  .toolbar-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .search-box { position: relative; display: inline-flex; align-items: center; }
  .search-box svg { position: absolute; left: 10px; color: var(--ink-3); pointer-events: none; }
  .search-input {
    height: 34px; width: 225px; padding: 0 11px 0 32px;
    border-radius: var(--radius-sm); border: 1px solid var(--border);
    background: var(--surface); font-size: 13px; color: var(--ink); outline: none;
  }
  .search-input:focus { border-color: var(--orange); box-shadow: 0 0 0 3px rgba(255, 111, 15, 0.12); }

  .q-list { display: flex; flex-direction: column; gap: 8px; }
  .q-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    overflow: hidden; transition: border-color 0.14s ease, box-shadow 0.14s ease;
  }
  .q-card:hover { border-color: var(--border-strong); }
  .q-card.open { border-color: var(--orange-border); box-shadow: 0 6px 24px rgba(17, 24, 39, 0.04); }

  .q-row {
    width: 100%; border: none; background: transparent; padding: 14px 18px;
    display: grid; grid-template-columns: 72px 92px minmax(0, 1.35fr) minmax(0, 1.25fr) 92px 20px;
    align-items: center; gap: 14px; text-align: left; cursor: pointer; color: inherit;
  }
  @media (max-width: 900px) {
    .q-row { grid-template-columns: 64px 88px minmax(0, 1fr) 74px 18px; }
    .q-preview-col { display: none; }
  }
  @media (max-width: 600px) {
    .q-row { grid-template-columns: 56px minmax(0, 1fr) 64px 18px; gap: 10px; padding: 12px 14px; }
    .q-badge-col { display: none; }
  }

  .q-num { font-size: 14.5px; font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .verdict-badge {
    display: inline-flex; align-items: center; justify-content: center;
    height: 24px; padding: 0 9px; border-radius: 999px; font-size: 11.5px; font-weight: 650; white-space: nowrap; width: fit-content;
  }
  .verdict-badge.SINGLE_SOURCE { background: var(--orange-soft); color: var(--orange-ink); border: 1px solid var(--orange-border); }
  .verdict-badge.MULTI_SOURCE_COMBO { background: var(--amber-soft); color: var(--amber-ink); border: 1px solid var(--amber-border); }
  .verdict-badge.UNIVERSAL_TYPE { background: var(--surface-muted); color: var(--ink-2); border: 1px solid var(--border); }
  .verdict-badge.ORIGINAL_OR_UNKNOWN { background: var(--bg-subtle); color: var(--ink-3); border: 1px dashed var(--border-strong); }
  .verdict-badge.pending { background: var(--surface-muted); color: var(--ink-3); }

  .q-source-col { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
  .q-source-main { font-size: 13.5px; font-weight: 650; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .q-source-main.muted-src { font-weight: 500; color: var(--ink-3); }
  .q-source-tags { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
  .op-tag { font-size: 11px; font-weight: 500; color: var(--ink-2); background: var(--surface-muted); padding: 1px 7px; border-radius: 5px; }
  .domain-tag { font-size: 11.5px; color: var(--ink-3); }
  .q-preview-col { font-size: 12.5px; color: var(--ink-2); overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; line-height: 1.45; }
  .q-score-col { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }
  .score-pct { font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .score-pct.high { color: var(--orange); }
  .mini-bar { width: 64px; height: 4px; border-radius: 999px; background: var(--surface-muted); overflow: hidden; }
  .mini-bar-fill { height: 100%; border-radius: 999px; background: var(--ink-3); }
  .mini-bar-fill.high { background: var(--orange); }
  .chevron { color: var(--ink-3); transition: transform 0.16s ease; display: inline-flex; align-items: center; justify-content: center; }
  .q-card.open .chevron { transform: rotate(180deg); color: var(--orange); }

  .q-detail { border-top: 1px solid var(--border); background: var(--bg-subtle); padding: 18px 20px 20px; display: flex; flex-direction: column; gap: 14px; }
  .diff-callout { background: var(--orange-soft); border: 1px solid var(--orange-border); border-radius: 12px; padding: 13px 16px; display: flex; flex-direction: column; gap: 6px; }
  .diff-callout-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .diff-callout-title { font-size: 12.5px; font-weight: 700; color: var(--orange-ink); }
  .diff-summary { font-size: 13.5px; font-weight: 600; color: var(--ink); }
  .diff-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; font-size: 12.5px; color: var(--ink-2); }
  @media (max-width: 720px) { .diff-grid { grid-template-columns: 1fr; } }

  .compare-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; align-items: start; }
  @media (max-width: 820px) { .compare-grid { grid-template-columns: 1fr; } }
  .problem-box { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; }
  .problem-box.source-box { border-color: var(--orange-border); }
  .problem-box-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .box-tag { font-size: 11.5px; font-weight: 700; color: var(--ink-2); }
  .source-box .box-tag { color: var(--orange-ink); }
  .box-meta { font-size: 12px; color: var(--ink-3); font-variant-numeric: tabular-nums; }
  .math-body { font-size: 14px; line-height: 1.75; white-space: pre-wrap; word-break: break-word; }
  .choices-list { display: flex; flex-wrap: wrap; gap: 8px 18px; padding-top: 8px; border-top: 1px solid var(--border); font-size: 13.5px; }
  .sub-fold { border-top: 1px solid var(--border); padding-top: 9px; font-size: 13px; }
  .sub-fold summary { cursor: pointer; font-size: 12.5px; font-weight: 600; color: var(--ink-2); user-select: none; list-style: none; }
  .sub-fold summary::-webkit-details-marker { display: none; }
  .sub-fold summary:hover { color: var(--orange); }
  .sub-fold-content { margin-top: 8px; padding: 10px 12px; border-radius: 8px; background: var(--bg-subtle); font-size: 13px; line-height: 1.7; color: var(--ink-2); white-space: pre-wrap; word-break: break-word; }
  .cand-list { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
  .cand-item { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 8px 12px; border-radius: 8px; background: var(--surface); border: 1px solid var(--border); font-size: 12.5px; }
  .cand-scores { font-family: var(--mono); font-size: 11.5px; color: var(--ink-3); white-space: nowrap; }

  /* =====================================================================
     Executive Summary Report Page (/report) — Editorial White & Orange
     ===================================================================== */
  .exec-hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 28px 30px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .exec-hero-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .exec-kicker {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 700;
    color: var(--orange);
    margin-bottom: 6px;
  }
  .exec-title {
    margin: 0;
    font-size: 26px;
    font-weight: 750;
    letter-spacing: -0.035em;
    line-height: 1.3;
    max-width: 780px;
  }
  .exec-submeta {
    margin-top: 6px;
    font-size: 13px;
    color: var(--ink-3);
  }
  .exec-kpi-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
  }
  @media (max-width: 760px) { .exec-kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .exec-kpi {
    padding: 14px 16px;
    border-radius: 12px;
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .exec-kpi.accent { background: var(--orange-soft); border-color: var(--orange-border); }
  .exec-kpi-label { font-size: 12px; font-weight: 500; color: var(--ink-2); }
  .exec-kpi-val { font-size: 24px; font-weight: 800; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
  .exec-kpi.accent .exec-kpi-val { color: var(--orange); }
  .exec-kpi-desc { font-size: 12px; color: var(--ink-3); }

  .exec-charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 860px) { .exec-charts-grid { grid-template-columns: 1fr; } }

  .editorial-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 880px) { .editorial-grid { grid-template-columns: 1fr; } }

  .prose-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px 26px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .prose-section { display: flex; flex-direction: column; gap: 6px; }
  .prose-section + .prose-section { padding-top: 16px; border-top: 1px solid var(--border); }
  .prose-h {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }
  .prose-p {
    margin: 0;
    font-size: 14px;
    line-height: 1.75;
    color: var(--ink-2);
    white-space: pre-wrap;
  }

  .notable-list { display: flex; flex-direction: column; gap: 10px; }
  .notable-item {
    padding: 13px 15px;
    border-radius: 12px;
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 5px;
    cursor: pointer;
    transition: border-color 0.14s ease, background 0.14s ease;
  }
  .notable-item:hover { border-color: var(--orange-border); background: var(--orange-soft); }
  .notable-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .notable-key { font-size: 14px; font-weight: 700; color: var(--ink); }
  .notable-tag {
    font-size: 11px; font-weight: 650; padding: 2px 8px; border-radius: 999px;
    background: var(--orange-soft); color: var(--orange-ink); border: 1px solid var(--orange-border);
  }
  .notable-comment { font-size: 13px; color: var(--ink-2); line-height: 1.6; }

  .strategy-list {
    margin: 0;
    padding: 0;
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .strategy-list li {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    font-size: 13.5px;
    line-height: 1.65;
    color: var(--ink-2);
  }
  .strategy-num {
    flex: none;
    width: 22px;
    height: 22px;
    border-radius: 7px;
    background: var(--orange-soft);
    color: var(--orange-ink);
    font-size: 12px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
  }

  /* =====================================================================
     Exam Design DNA & Predicted Variant Study Page (/study)
     ===================================================================== */
  .dna-hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px 28px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .dna-head-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .dna-name {
    margin: 0;
    font-size: 22px;
    font-weight: 750;
    letter-spacing: -0.03em;
    color: var(--ink);
  }
  .dna-tagline {
    margin: 5px 0 0;
    font-size: 14px;
    color: var(--ink-2);
    max-width: 720px;
  }
  .dna-recipes {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }
  .recipe-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 11px;
    border-radius: 9px;
    background: var(--orange-soft);
    border: 1px solid var(--orange-border);
    color: var(--orange-ink);
    font-size: 12.5px;
    font-weight: 550;
  }

  .studio-bar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .studio-controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .studio-field {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink-2);
  }
  .studio-select {
    appearance: none;
    height: 34px;
    padding: 0 28px 0 11px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border-strong);
    background: var(--bg-subtle);
    color: var(--ink);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%238b95a1' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 9px center;
  }
  .studio-select:focus { border-color: var(--orange); background-color: #fff; outline: none; }

  .study-scorebar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .score-stats {
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
    font-size: 13px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .score-stats strong { color: var(--orange); }

  .p-nav-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .p-nav-pill {
    height: 32px;
    min-width: 44px;
    padding: 0 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-2);
    font-size: 12.5px;
    font-weight: 650;
    font-variant-numeric: tabular-nums;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .p-nav-pill:hover { border-color: var(--border-strong); color: var(--ink); }
  .p-nav-pill.active { border-color: var(--ink); background: var(--ink); color: #fff; }
  .p-nav-pill.st-correct { border-color: var(--orange-border); background: var(--orange-soft); color: var(--orange-ink); }
  .p-nav-pill.st-correct.active { background: var(--orange); border-color: var(--orange); color: #fff; }
  .p-nav-pill.st-wrong { border-color: var(--danger-border); background: var(--danger-soft); color: var(--danger); }
  .p-nav-pill.st-wrong.active { background: var(--danger); border-color: var(--danger); color: #fff; }

  .study-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px 26px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .study-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .study-badges {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .diff-badge {
    display: inline-flex;
    align-items: center;
    height: 24px;
    padding: 0 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
  }
  .diff-badge.기본 { background: var(--surface-muted); color: var(--ink-2); }
  .diff-badge.중상 { background: var(--amber-soft); color: var(--amber-ink); border: 1px solid var(--amber-border); }
  .diff-badge.킬러 { background: var(--orange-soft); color: var(--orange-ink); border: 1px solid var(--orange-border); }

  .dna-rationale-bar {
    padding: 10px 13px;
    border-radius: 10px;
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    font-size: 12.5px;
    color: var(--ink-2);
    display: flex;
    align-items: baseline;
    gap: 8px;
  }
  .dna-rationale-bar strong { color: var(--orange-ink); flex: none; font-size: 12px; }

  .study-problem-body {
    font-size: 15px;
    line-height: 1.85;
    color: var(--ink);
    white-space: pre-wrap;
    word-break: break-word;
    padding: 4px 0;
  }

  .choice-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  @media (max-width: 680px) { .choice-grid { grid-template-columns: 1fr; } }
  .choice-btn {
    border: 1.5px solid var(--border);
    background: var(--surface);
    border-radius: 11px;
    padding: 12px 15px;
    text-align: left;
    font-size: 14px;
    color: var(--ink);
    cursor: pointer;
    transition: border-color 0.14s ease, background 0.14s ease;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .choice-btn:hover { border-color: var(--border-strong); background: var(--surface-hover); }
  .choice-btn.selected { border-color: var(--orange); background: var(--orange-soft); }
  .choice-btn.is-correct { border-color: var(--orange); background: var(--orange-soft); color: var(--orange-ink); font-weight: 600; }
  .choice-btn.is-wrong { border-color: var(--danger); background: var(--danger-soft); color: var(--danger); }

  .short-answer-row {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .short-input {
    height: 40px;
    min-width: 240px;
    flex: 1;
    max-width: 360px;
    padding: 0 14px;
    border-radius: 10px;
    border: 1.5px solid var(--border-strong);
    background: var(--bg-subtle);
    font-size: 14px;
    color: var(--ink);
    outline: none;
  }
  .short-input:focus { border-color: var(--orange); background: #fff; box-shadow: 0 0 0 3px rgba(255, 111, 15, 0.12); }

  .study-actions {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }
  .study-actions-left, .study-actions-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .feedback-banner {
    padding: 11px 14px;
    border-radius: 10px;
    font-size: 13.5px;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .feedback-banner.correct { background: var(--orange-soft); border: 1px solid var(--orange-border); color: var(--orange-ink); }
  .feedback-banner.wrong { background: var(--danger-soft); border: 1px solid var(--danger-border); color: var(--danger); }

  .hint-box {
    padding: 12px 15px;
    border-radius: 10px;
    background: var(--amber-soft);
    border: 1px solid var(--amber-border);
    font-size: 13.5px;
    color: var(--ink);
    line-height: 1.7;
  }
  .solution-box {
    padding: 16px 18px;
    border-radius: 12px;
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .trap-note {
    padding: 10px 13px;
    border-radius: 9px;
    background: var(--surface);
    border-left: 3px solid var(--orange);
    font-size: 13px;
    color: var(--ink-2);
  }

  .corpus-card {
    width: 100%;
    text-align: left;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .corpus-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .corpus-title-wrap {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .step-num {
    width: 22px;
    height: 22px;
    border-radius: 7px;
    background: var(--ink);
    color: #fff;
    font-size: 12px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
  }
  .corpus-title {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .corpus-count {
    font-size: 12px;
    color: var(--ink-3);
    font-variant-numeric: tabular-nums;
  }
  .corpus-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    height: 22px;
    padding: 0 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 650;
    border: 1px solid var(--border);
    background: var(--surface-muted);
    color: var(--ink-2);
  }
  .corpus-status-pill.ready { background: var(--orange-soft); border-color: var(--orange-border); color: var(--orange-ink); }
  .corpus-status-pill.indexing { background: var(--amber-soft); border-color: var(--amber-border); color: var(--amber-ink); }
  .corpus-status-pill.error { background: var(--danger-soft); border-color: var(--danger-border); color: var(--danger); }
  .corpus-desc {
    margin: 0;
    font-size: 13px;
    color: var(--ink-2);
    line-height: 1.6;
  }
  .corpus-drop {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 16px;
    border-radius: var(--radius);
    border: 1.5px dashed var(--border-strong);
    background: var(--bg-subtle);
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .corpus-drop:hover, .corpus-drop.dragover {
    border-color: var(--orange);
    background: var(--orange-soft);
  }
  .corpus-drop-icon {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: var(--orange-soft);
    border: 1px solid var(--orange-border);
    color: var(--orange);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
  }
  .corpus-drop-title { font-size: 13.5px; font-weight: 650; }
  .corpus-drop-desc { font-size: 11.5px; color: var(--ink-3); margin-top: 2px; }
  .corpus-drop .btn { margin-left: auto; }

  .corpus-progress {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 12px 14px;
    border-radius: var(--radius);
    background: var(--amber-soft);
    border: 1px solid var(--amber-border);
  }
  .corpus-progress-head {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink);
    flex-wrap: wrap;
  }
  .corpus-progress-meta { margin-left: auto; color: var(--ink-3); font-variant-numeric: tabular-nums; font-weight: 500; }
  .corpus-progress .bar-fill { background: var(--amber-ink); }

  .corpus-books {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .corpus-book-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 12px;
    border-radius: 9px;
    border: 1px solid var(--border);
    background: var(--bg-subtle);
    font-size: 12.5px;
  }
  .corpus-book-name {
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex: 1;
    min-width: 0;
  }
  .corpus-book-meta { color: var(--ink-3); font-variant-numeric: tabular-nums; flex: none; }
  .corpus-actions { display: flex; justify-content: flex-end; }
  .exam-step.disabled #dropzone { opacity: 0.55; cursor: not-allowed; }
  .exam-step.disabled #dropzone:hover { border-color: var(--border-strong); background: var(--surface); box-shadow: none; }

  .empty-state {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 40px 20px;
    text-align: center;
    color: var(--ink-3);
    font-size: 13.5px;
  }

  .katex { font-size: 1.04em; }
  .katex-display { margin: 0.65em 0; overflow-x: auto; overflow-y: hidden; padding: 2px 0; }

  @media print {
    .topbar, .drag-overlay, .error-banner, #uploadSection, #progressSection, .no-print { display: none !important; }
    body { background: #ffffff; }
    .page { max-width: 100%; padding: 0; }
    .exec-hero, .prose-card, .ztd-chart-slot { break-inside: avoid; }
  }
</style>
</head>
<body>

<div id="dragOverlay" class="drag-overlay">
  <div class="drag-overlay-box">
    <div class="drop-icon" style="margin:0 auto;">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>
    </div>
    <h2>여기에 시험지 PDF를 놓으세요</h2>
    <p>드롭하면 즉시 문항 판독과 출처 분석, 총평 리포트 작성을 시작합니다</p>
  </div>
</div>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand-group">
      <a class="brand" href="/" id="brandHomeLink">
        <span class="brand-mark" aria-hidden="true">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
        </span>
        <span class="brand-name">Preimage</span>
      </a>
      <nav id="pageNavTabs" class="nav-tabs" style="display:none;" aria-label="리포트 페이지 전환">
        <button id="tabItems" class="nav-tab active" type="button" data-page="items">문항별 출처</button>
        <button id="tabReport" class="nav-tab" type="button" data-page="report">총평 리포트</button>
        <button id="tabStudy" class="nav-tab" type="button" data-page="study">예상 변형 학습</button>
        <button id="tabCorpus" class="nav-tab" type="button" data-page="corpus">교재 DB</button>
      </nav>
    </div>

    <div class="topbar-actions">
      <span id="corpusPill" class="corpus-pill" style="display:none;">
        <span class="corpus-dot"></span>
        <span id="corpusText"></span>
      </span>
      <select id="historySelect" class="history-select" style="display:none;" title="이전 분석 기록"></select>
      <button id="newUploadBtn" class="btn btn-primary" type="button" style="display:none;">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>
        시험지 분석
      </button>
    </div>
  </div>
</header>

<input id="fileInput" type="file" accept="application/pdf,.pdf" hidden />
<input id="corpusFileInput" type="file" accept="application/pdf,.pdf" multiple hidden />

<main class="page">
  <div id="errorBanner" class="error-banner">
    <span id="errorText"></span>
    <button id="dismissErrorBtn" class="btn" type="button" style="height:28px;font-size:12px;">닫기</button>
  </div>

  <!-- Upload Hero (Step 1: textbook DB, Step 2: exam paper) -->
  <section id="uploadSection" class="upload-wrap" style="display:none;">
    <div>
      <h1 class="upload-hero-title">부교재로 <span>DB를 만들고</span>, 시험지로<br /><span>출처 일치율</span>을 확인하세요</h1>
      <p class="upload-hero-sub">① 부교재 PDF를 올려 교재 DB를 구성한 뒤 ② 시험지를 올리면 문항별 출처 대조와 총평 리포트가 자동으로 완성됩니다.</p>
    </div>

    <!-- STEP 1: Textbook corpus -->
    <div class="corpus-card">
      <div class="corpus-head">
        <div class="corpus-title-wrap">
          <span class="step-num">1</span>
          <span class="corpus-title">교재 DB 구성</span>
          <span id="corpusStatusPill" class="corpus-status-pill idle">비어 있음</span>
        </div>
        <span id="corpusCountText" class="corpus-count"></span>
      </div>
      <p class="corpus-desc">부교재 PDF를 끌어다 놓으면 OCR → 해설 생성 → 구조 분석 → 임베딩까지 자동으로 인덱싱합니다. 여러 권을 한 번에 올릴 수 있습니다.</p>

      <div id="corpusDropzone" class="corpus-drop" role="button" tabindex="0" aria-label="부교재 PDF 업로드">
        <div class="corpus-drop-icon">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>
        </div>
        <div>
          <div class="corpus-drop-title">부교재 PDF를 여기에 놓기 (여러 권 동시 가능)</div>
          <div class="corpus-drop-desc">예: 마플 교과서, 개념원리, 쎈, 부교재 프린트</div>
        </div>
        <button id="pickCorpusBtn" class="btn" type="button">교재 PDF 선택</button>
      </div>

      <div id="corpusProgress" class="corpus-progress" style="display:none;">
        <div class="corpus-progress-head">
          <span class="spinner"></span>
          <span id="corpusProgressText">교재를 인덱싱하고 있어요...</span>
          <span id="corpusProgressMeta" class="corpus-progress-meta"></span>
        </div>
        <div class="bar-track"><div id="corpusProgressFill" class="bar-fill" style="width:6%;"></div></div>
        <div id="corpusProgressSteps" class="step-crumbs"></div>
      </div>

      <div id="corpusBooks" class="corpus-books"></div>

      <div class="corpus-actions">
        <button id="resetCorpusBtn" class="btn" type="button" style="height:30px;font-size:12px;">DB 초기화</button>
      </div>
    </div>

    <!-- STEP 2: Exam paper -->
    <div id="examStepCard" class="corpus-card exam-step">
      <div class="corpus-head">
        <div class="corpus-title-wrap">
          <span class="step-num">2</span>
          <span class="corpus-title">시험지 분석</span>
          <span id="examStepPill" class="corpus-status-pill idle">DB 필요</span>
        </div>
      </div>

      <div id="dropzone" class="dropzone" role="button" tabindex="0" aria-label="시험지 PDF 업로드">
        <div class="drop-icon">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><path d="M12 18v-6"/><path d="m9 15 3-3 3 3"/></svg>
        </div>
        <div id="examDropTitle" class="drop-title">시험지 PDF를 여기에 끌어다 놓거나 클릭하세요</div>
        <div id="examDropDesc" class="drop-desc">학교 내신 시험지 · 모의고사 PDF 지원 (최대 250MB)</div>
        <button id="pickFileBtn" class="btn btn-primary" type="button" style="margin-top:4px;">PDF 파일 선택</button>
      </div>

      <div class="upload-options">
        <label class="opt-check">
          <input id="optWithDiff" type="checkbox" checked />
          <span>변형 포인트 분석 포함</span>
        </label>
        <label class="opt-check">
          <input id="optResume" type="checkbox" checked />
          <span>이전 캐시 이어쓰기</span>
        </label>
        <label class="opt-check">
          <span>페이지 범위</span>
          <input id="optPages" class="opt-input" type="text" placeholder="전체 (예: 1-4)" />
        </label>
      </div>

      <div id="indexedBooksNote" class="indexed-books-note"></div>
    </div>
  </section>

  <!-- Live Progress (Only visible while running) -->
  <section id="progressSection" class="progress-card" style="display:none;">
    <div class="progress-head">
      <div class="progress-title-wrap">
        <span class="spinner"></span>
        <span id="progressTitle" class="progress-title">시험지를 분석하고 있어요...</span>
      </div>
      <span id="progressMeta" class="progress-meta">00:00</span>
    </div>
    <div class="bar-track"><div id="progressBarFill" class="bar-fill" style="width:6%;"></div></div>
    <div id="stepCrumbs" class="step-crumbs"></div>
  </section>

  <!-- PAGE 1: Question-by-Question Source Tracing -->
  <section id="itemsPage" style="display:none;flex-direction:column;gap:18px;">
    <div class="summary-card">
      <div class="summary-top">
        <div class="summary-heading">
          <span class="summary-eyebrow">문항별 출처 분석</span>
          <h1 id="reportTitle" class="summary-title">-</h1>
          <p id="summaryHeadline" class="summary-headline" style="display:none;"></p>
        </div>
        <div id="metricsGrid" class="metrics-grid"></div>
      </div>
    </div>

    <div id="itemsChartsStrip" class="ztd-strip" style="display:none;">
      <div id="chartOverviewMix" class="ztd-chart-slot"></div>
      <div id="chartOverviewBooks" class="ztd-chart-slot"></div>
    </div>

    <div class="toolbar">
      <div id="filterPills" class="filter-pills"></div>
      <div class="toolbar-right">
        <div class="search-box">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
          <input id="searchInput" class="search-input" type="search" placeholder="문항, 교재, 변형 유형 검색" />
        </div>
        <button id="toggleAllBtn" class="btn" type="button">모두 펼치기</button>
      </div>
    </div>

    <div id="questionList" class="q-list"></div>
  </section>

  <!-- PAGE 2: Dedicated Executive Summary Report Page (/report) -->
  <section id="execPage" style="display:none;flex-direction:column;gap:18px;">
    <div class="exec-hero">
      <div class="exec-hero-top">
        <div>
          <div class="exec-kicker">시험지 전체 총평 리포트</div>
          <h1 id="execHeadline" class="exec-title">총평 리포트를 작성하고 있습니다...</h1>
          <div id="execSubmeta" class="exec-submeta"></div>
        </div>
        <div class="no-print" style="display:flex;gap:8px;flex-wrap:wrap;">
          <button id="goStudyFromReportBtn" class="btn btn-primary" type="button">
            DNA 예상 변형 풀기 →
          </button>
          <button id="printReportBtn" class="btn" type="button">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect width="12" height="8" x="6" y="14"/></svg>
            인쇄 / PDF 저장
          </button>
        </div>
      </div>
      <div id="execKpiRow" class="exec-kpi-row"></div>
    </div>

    <!-- ztd-charts 4-Chart Analytical Grid -->
    <div id="execChartsGrid" class="exec-charts-grid">
      <div id="execChartVerdict" class="ztd-chart-slot"></div>
      <div id="execChartDomain" class="ztd-chart-slot"></div>
      <div id="execChartScatter" class="ztd-chart-slot"></div>
      <div id="execChartOps" class="ztd-chart-slot"></div>
    </div>

    <!-- Editorial Critique + Notable Items & Study Strategy -->
    <div class="editorial-grid">
      <article id="execProseCard" class="prose-card"></article>
      <div style="display:flex;flex-direction:column;gap:16px;">
        <section id="execNotableCard" class="prose-card"></section>
        <section id="execStrategyCard" class="prose-card"></section>
      </div>
    </div>
  </section>

  <!-- PAGE 3: Exam Design DNA & Predicted Variant Study Studio (/study) -->
  <section id="studyPage" style="display:none;flex-direction:column;gap:18px;">
    <div class="dna-hero">
      <div class="dna-head-row">
        <div>
          <div class="exec-kicker">시험 출제 설계 DNA</div>
          <h1 id="dnaName" class="dna-name">출제 설계 DNA 준비 중...</h1>
          <p id="dnaTagline" class="dna-tagline"></p>
        </div>
        <div id="dnaAxesChips" class="metrics-grid"></div>
      </div>
      <div id="dnaRecipes" class="dna-recipes" style="display:none;"></div>
    </div>

    <div id="dnaChartsStrip" class="ztd-strip" style="display:none;">
      <div id="dnaChartOperators" class="ztd-chart-slot"></div>
      <div id="dnaChartDomains" class="ztd-chart-slot"></div>
    </div>

    <!-- Generation Control Bar -->
    <div id="studioControlBar" class="studio-bar no-print">
      <div class="studio-controls">
        <label class="studio-field">
          <span>출처 부교재</span>
          <select id="studyBookSelect" class="studio-select"></select>
        </label>
        <label class="studio-field">
          <span>문항 수</span>
          <select id="studyCountSelect" class="studio-select">
            <option value="5">5문항 (핵심)</option>
            <option value="8" selected>8문항 (실전)</option>
            <option value="12">12문항 (집중)</option>
          </select>
        </label>
        <label class="studio-field">
          <span>난이도</span>
          <select id="studyDiffSelect" class="studio-select">
            <option value="balanced" selected>실전 균형</option>
            <option value="upper">중상 집중</option>
            <option value="killer">킬러 집중</option>
          </select>
        </label>
        <label class="studio-field">
          <span>집중 단원</span>
          <select id="studyDomainSelect" class="studio-select">
            <option value="">시험지 비율 유지</option>
          </select>
        </label>
      </div>
      <button id="generateStudyBtn" class="btn btn-primary" type="button">
        출처 부교재에서 변형 문제 생성
      </button>
    </div>

    <!-- Live Study Generation Progress -->
    <div id="studyProgressCard" class="progress-card" style="display:none;">
      <div class="progress-head">
        <div class="progress-title-wrap">
          <span class="spinner"></span>
          <span id="studyProgressTitle" class="progress-title">예상 변형 문제를 생성하고 있어요...</span>
        </div>
        <span id="studyProgressMeta" class="progress-meta">0/8</span>
      </div>
      <div class="bar-track"><div id="studyProgressFill" class="bar-fill" style="width:8%;"></div></div>
    </div>

    <!-- Practice Scoreboard + Navigator -->
    <div id="studyPracticeWrap" style="display:none;flex-direction:column;gap:14px;">
      <div class="study-scorebar no-print">
        <div id="studyScoreStats" class="score-stats"></div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <button id="studyWrongOnlyBtn" class="btn" type="button" style="height:30px;font-size:12px;">오답만 보기</button>
          <button id="studyViewModeBtn" class="btn" type="button" style="height:30px;font-size:12px;">전체 펼치기</button>
          <button id="studyResetBtn" class="btn" type="button" style="height:30px;font-size:12px;">풀이 초기화</button>
          <button id="printStudyBtn" class="btn" type="button" style="height:30px;font-size:12px;">시험지 인쇄</button>
        </div>
      </div>

      <div id="studyNavStrip" class="p-nav-strip no-print"></div>
      <div id="studyProblemsContainer" style="display:flex;flex-direction:column;gap:14px;"></div>
    </div>

    <div id="studyEmptyState" class="empty-state" style="display:none;">
      출처 부교재에서 기출 경향에 맞는 미출제 시드를 선별해 예상 변형 문제를 만들어 보세요.
    </div>
  </section>
</main>

<!-- ztd-charts React ESM Bridge (Zero Build Step) -->
<script type="module">
  import React from "https://esm.sh/react@18.3.1";
  import { createRoot } from "https://esm.sh/react-dom@18.3.1/client";
  import { ThemeProvider, Chart } from "https://esm.sh/ztd-charts@0.13.1?deps=react@18.3.1,react-dom@18.3.1";

  const ZTD_THEME = {
    accent: "#FF6F0F",
    accentText: "#C94C00",
    accent2: "#111827",
    accent3: "#F59E0B",
    bg: "#FFFFFF",
    panel: "#FFFFFF",
    ink: "#111827",
    muted: "#4E5968",
    dim: "#D5D9E2",
  };

  const roots = new Map();
  const lastSpecs = new Map();

  class ChartErrorBoundary extends React.Component {
    constructor(props) {
      super(props);
      this.state = { error: null };
    }
    static getDerivedStateFromError(error) {
      return { error };
    }
    componentDidUpdate(prevProps) {
      if (prevProps.specKey !== this.props.specKey && this.state.error) {
        this.setState({ error: null });
      }
    }
    render() {
      if (this.state.error) {
        return React.createElement(
          "div",
          { style: { padding: "20px", fontSize: "13px", color: "#8b95a1" } },
          "차트를 표시할 수 없습니다: " + String(this.state.error.message || this.state.error)
        );
      }
      return this.props.children;
    }
  }

  function mountZtdChart(containerId, spec) {
    const el = document.getElementById(containerId);
    if (!el) return;
    if (!spec) {
      el.style.display = "none";
      return;
    }
    el.style.display = "";
    const sig = JSON.stringify(spec);
    if (lastSpecs.get(containerId) === sig) return;
    lastSpecs.set(containerId, sig);

    let root = roots.get(containerId);
    if (!root) {
      el.innerHTML = "";
      root = createRoot(el);
      roots.set(containerId, root);
    }

    root.render(
      React.createElement(
        ChartErrorBoundary,
        { specKey: sig },
        React.createElement(
          ThemeProvider,
          { base: "light", theme: ZTD_THEME, locale: "ko-KR" },
          React.createElement(Chart, { spec })
        )
      )
    );
  }

  window.__ZTD_RENDER__ = mountZtdChart;
  window.dispatchEvent(new Event("ztd-ready"));
</script>

<script>
/*__DEFAULT_PAGE__*/
/*__STANDALONE_STATE__*/
(() => {
  const VERDICT_META = {
    SINGLE_SOURCE: { label: "단일 출처" },
    MULTI_SOURCE_COMBO: { label: "조합 변형" },
    UNIVERSAL_TYPE: { label: "보편 유형" },
    ORIGINAL_OR_UNKNOWN: { label: "자체 출제" },
  };

  const STAGE_LABEL = {
    merged: "대기 중",
    solving: "풀이 생성",
    solved: "풀이 완료",
    ir_running: "구조 분석",
    ir_done: "매칭 대기",
    matching: "출처 대조",
    matched: "변형 분석",
    diff_running: "변형 분석",
    done: "완료",
    error: "오류",
  };

  let state = null;
  function _detectInitialPage() {
    if (window.__DEFAULT_PAGE__ === "study" || location.pathname === "/study" || location.hash === "#/study") return "study";
    if (window.__DEFAULT_PAGE__ === "report" || location.pathname === "/report" || location.hash === "#/report") return "report";
    if (window.__DEFAULT_PAGE__ === "corpus" || location.pathname === "/corpus" || location.hash === "#/corpus") return "corpus";
    return "items";
  }
  let currentPage = _detectInitialPage();
  let showUploadModal = false;
  let filterVerdict = "ALL";
  let searchQuery = "";
  let expandedKeys = new Set();
  let allExpanded = false;
  let lastRenderedItemsHash = "";

  // Interactive Study Studio state
  let studyActiveIdx = 0;
  let studyWrongOnly = false;
  let studyAllMode = false;
  let studyLocal = {};  // problem_id -> { selected, input, checked, correct, showHint, showSolution }
  let studyStorageKey = "";
  let lastStudyRenderHash = "";

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtClock(sec) {
    const total = Math.max(0, Math.floor(Number(sec || 0)));
    return `${String(Math.floor(total / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
  }

  function pctInt(val) {
    if (val === null || val === undefined) return null;
    return Math.round(Number(val) * 100);
  }

  function shortBookName(name) {
    if (!name) return "";
    return name.length > 18 ? name.slice(0, 17) + "…" : name;
  }

  function renderMath(rootEl) {
    if (!rootEl || typeof window.renderMathInElement !== "function") return;
    try {
      window.renderMathInElement(rootEl, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
        strict: false,
      });
    } catch (_) {}
  }

  function renderChartSafe(id, spec) {
    if (typeof window.__ZTD_RENDER__ === "function") {
      if (spec && window.__INITIAL_STATE__) {
        spec = {
          ...spec,
          options: { ...(spec.options || {}), animate: false },
        };
      }
      window.__ZTD_RENDER__(id, spec);
    }
  }

  function navigatePage(nextPage, pushUrl = true) {
    currentPage = (nextPage === "report" || nextPage === "study" || nextPage === "corpus") ? nextPage : "items";
    showUploadModal = false;
    if (pushUrl && !window.__INITIAL_STATE__) {
      const targetPath = currentPage === "report" ? "/report" : (currentPage === "study" ? "/study" : (currentPage === "corpus" ? "/corpus" : "/"));
      if (location.pathname !== targetPath) {
        history.pushState({ page: currentPage }, "", targetPath);
      }
    }
    if (state) applyState(state);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  window.addEventListener("popstate", () => {
    currentPage = location.pathname === "/report" ? "report" : (location.pathname === "/study" ? "study" : (location.pathname === "/corpus" ? "corpus" : "items"));
    if (state) applyState(state);
  });

  function showError(msg) {
    if (!msg) {
      $("errorBanner").classList.remove("visible");
      return;
    }
    $("errorText").textContent = msg;
    $("errorBanner").classList.add("visible");
  }

  async function uploadPdfFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      showError("PDF 파일만 업로드할 수 있습니다.");
      return;
    }
    showError("");
    const withDiff = $("optWithDiff") ? ($("optWithDiff").checked ? "1" : "0") : "1";
    const resume = $("optResume") ? ($("optResume").checked ? "1" : "0") : "1";
    const pages = $("optPages") ? $("optPages").value.trim() : "";

    const params = new URLSearchParams({ with_diff: withDiff, resume });
    if (pages) params.set("pages", pages);

    try {
      const res = await fetch(`/api/upload?${params.toString()}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/pdf",
          "X-File-Name": encodeURIComponent(file.name),
        },
        body: file,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showError(data.error || "시험지 업로드에 실패했습니다.");
        return;
      }
      showUploadModal = false;
      currentPage = "items";
      expandedKeys.clear();
      allExpanded = false;
      filterVerdict = "ALL";
      searchQuery = "";
      $("searchInput").value = "";
    } catch (err) {
      showError("서버 연결 중 오류가 발생했습니다: " + err.message);
    }
  }

  async function loadHistoryReport(reportId) {
    if (!reportId) return;
    try {
      const res = await fetch("/api/history/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: reportId }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showError(data.error || "리포트를 불러오지 못했습니다.");
        return;
      }
      showUploadModal = false;
      expandedKeys.clear();
      allExpanded = false;
      lastRenderedItemsHash = "";
    } catch (err) {
      showError("리포트 로드 오류: " + err.message);
    }
  }

  function isUploadVisible(s) {
    if (!s) return true;
    const uploadEnabled = Boolean(s.index_info && s.index_info.upload_enabled);
    if (currentPage === "corpus") return uploadEnabled && s.status !== "running" && s.status !== "initializing";
    if (!uploadEnabled) return false;
    if (s.status === "running" || s.status === "initializing") return false;
    return s.status === "idle" || showUploadModal;
  }

  function corpusReady(s) {
    const corpus = (s && s.corpus) || {};
    const nItems = Number((s && s.index_info && s.index_info.n_items) || corpus.n_items || 0);
    return nItems > 0;
  }

  function computeAnalytics(s) {
    const items = s.items || [];
    const counts = {
      ALL: items.length,
      SINGLE_SOURCE: 0,
      MULTI_SOURCE_COMBO: 0,
      UNIVERSAL_TYPE: 0,
      ORIGINAL_OR_UNKNOWN: 0,
    };
    const domainMap = new Map();
    const opMap = new Map();
    const scatterRows = [];
    let surfaceSum = 0;
    let logicSum = 0;
    let matchedScoredCount = 0;

    for (const it of items) {
      if (it.verdict && counts[it.verdict] !== undefined) counts[it.verdict]++;
      const isMatched = it.verdict === "SINGLE_SOURCE" || it.verdict === "MULTI_SOURCE_COMBO";

      if (it.domain) {
        const parts = it.domain.split("_").filter(Boolean);
        const cleanDomain = parts.length >= 2 ? parts[parts.length - 1] : it.domain;
        const prev = domainMap.get(cleanDomain) || { domain: cleanDomain, total: 0, matched: 0 };
        prev.total += 1;
        if (isMatched) prev.matched += 1;
        domainMap.set(cleanDomain, prev);
      }

      if (it.surface_inheritance !== null && it.logic_preservation !== null) {
        if (isMatched) {
          surfaceSum += Number(it.surface_inheritance);
          logicSum += Number(it.logic_preservation);
          matchedScoredCount += 1;
        }
        scatterRows.push({
          label: it.item_key,
          surface: Math.round(Number(it.surface_inheritance) * 100),
          logic: Math.round(Number(it.logic_preservation) * 100),
          verdict: VERDICT_META[it.verdict]?.label || "분석 중",
        });
      }

      const ops = (it.transformation_diff && it.transformation_diff.operators) || [];
      for (const op of ops) {
        const cleanOp = op.replaceAll("_", " ");
        opMap.set(cleanOp, (opMap.get(cleanOp) || 0) + 1);
      }
    }

    const matched = counts.SINGLE_SOURCE + counts.MULTI_SOURCE_COMBO;
    const matchRate = items.length ? Math.round((matched / items.length) * 100) : 0;
    const avgSurface = matchedScoredCount ? Math.round((surfaceSum / matchedScoredCount) * 100) : 0;
    const avgLogic = matchedScoredCount ? Math.round((logicSum / matchedScoredCount) * 100) : 0;

    const domainRows = Array.from(domainMap.values())
      .sort((a, b) => b.total - a.total)
      .slice(0, 8);

    const opRows = Array.from(opMap.entries())
      .map(([op, count]) => ({ op, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 8);

    return {
      items,
      counts,
      matched,
      matchRate,
      avgSurface,
      avgLogic,
      domainRows,
      opRows,
      scatterRows,
    };
  }

  function renderTopbar(s) {
    const idxInfo = s.index_info || {};
    const cfg = s.config || {};
    const isRunning = s.status === "running" || s.status === "initializing";
    const hasResult = s.status !== "idle" && !isUploadVisible(s);
    const uploadEnabled = Boolean(idxInfo.upload_enabled);

    $("pageNavTabs").style.display = (hasResult || uploadEnabled) ? "inline-flex" : "none";
    $("tabItems").classList.toggle("active", currentPage === "items");
    $("tabReport").classList.toggle("active", currentPage === "report");
    $("tabStudy").classList.toggle("active", currentPage === "study");
    const tabCorpusEl = $("tabCorpus");
    if (tabCorpusEl) {
      tabCorpusEl.classList.toggle("active", currentPage === "corpus");
      tabCorpusEl.style.display = uploadEnabled ? "" : "none";
    }

    if (idxInfo.n_books > 0) {
      $("corpusPill").style.display = "inline-flex";
      const itemsLabel = idxInfo.n_items ? ` · ${idxInfo.n_items.toLocaleString()}문항` : "";
      $("corpusText").textContent = `교재 ${idxInfo.n_books}권${itemsLabel}`;
    } else {
      $("corpusPill").style.display = "none";
    }

    const hist = s.history || [];
    const sel = $("historySelect");
    if (hist.length > 0 && idxInfo.upload_enabled) {
      sel.style.display = "";
      const currentVal = cfg.exam_name || "";
      const opts = [`<option value="">이전 분석 기록 (${hist.length})</option>`].concat(
        hist.map((h) => `<option value="${esc(h.id)}" ${h.exam_name === currentVal ? "selected" : ""}>${esc(h.exam_name)}</option>`)
      );
      const nextHtml = opts.join("");
      if (sel.dataset.rendered !== nextHtml) {
        sel.innerHTML = nextHtml;
        sel.dataset.rendered = nextHtml;
      }
      sel.disabled = isRunning;
    } else {
      sel.style.display = "none";
    }

    const btn = $("newUploadBtn");
    if (idxInfo.upload_enabled && !isUploadVisible(s)) {
      btn.style.display = "inline-flex";
      btn.disabled = isRunning;
    } else {
      btn.style.display = "none";
    }
  }

  const CORPUS_PHASES = [
    { key: "ocr", label: "문항 판독" },
    { key: "solve", label: "해설 생성" },
    { key: "ir3", label: "구조 분석" },
    { key: "embed", label: "임베딩" },
    { key: "ibf", label: "IBF 계산" },
    { key: "store", label: "인덱스 저장" },
  ];

  function renderCorpusCard(s) {
    const corpus = s.corpus || {};
    const status = corpus.status || "idle";
    const ready = corpusReady(s);
    const isIndexing = status === "indexing";
    const nBooks = Number((s.index_info && s.index_info.n_books) || corpus.n_books || 0);
    const nItems = Number((s.index_info && s.index_info.n_items) || corpus.n_items || 0);

    const pill = $("corpusStatusPill");
    if (pill) {
      const cls = status === "error" ? "error" : (isIndexing ? "indexing" : (ready ? "ready" : "idle"));
      pill.className = `corpus-status-pill ${cls}`;
      pill.textContent = status === "error" ? "오류" : (isIndexing ? "인덱싱 중" : (ready ? "준비됨" : "비어 있음"));
    }
    if ($("corpusCountText")) {
      $("corpusCountText").textContent = nBooks ? `교재 ${nBooks}권 · ${nItems.toLocaleString()}문항` : "";
    }

    // Progress bar
    const prog = $("corpusProgress");
    if (prog) {
      prog.style.display = isIndexing ? "flex" : "none";
      if (isIndexing) {
        const total = Number(corpus.total || 0);
        const done = Number(corpus.completed || 0);
        const pct = total > 0 ? Math.min(96, Math.max(6, Math.round((done / total) * 100))) : 40;
        $("corpusProgressFill").style.width = `${pct}%`;
        $("corpusProgressText").textContent = corpus.message || "교재를 인덱싱하고 있어요...";
        $("corpusProgressMeta").textContent = total > 0 ? `${done}/${total}` : "";
        const phaseIdx = CORPUS_PHASES.findIndex((p) => p.key === corpus.phase);
        $("corpusProgressSteps").innerHTML = CORPUS_PHASES.map((p, i) => {
          const cls = i === phaseIdx ? "active" : (phaseIdx >= 0 && i < phaseIdx ? "done" : "");
          return `<span class="crumb ${cls}"><span class="crumb-dot"></span>${esc(p.label)}</span>`;
        }).join("");
      }
    }

    // Books list
    const booksEl = $("corpusBooks");
    if (booksEl) {
      const books = corpus.books || [];
      if (!books.length) {
        booksEl.innerHTML = ready
          ? `<div class="corpus-book-row"><span class="corpus-book-name">등록된 교재 ${nBooks}권</span><span class="corpus-book-meta">${nItems.toLocaleString()}문항</span></div>`
          : "";
      } else {
        booksEl.innerHTML = books.slice(0, 12).map((b) => {
          const st = b.status === "processing" ? "인덱싱 중" : (b.status === "error" ? "실패" : `${b.n_items || 0}문항`);
          return `
            <div class="corpus-book-row">
              <span class="corpus-book-name" title="${esc(b.pdf_name || b.stem)}">${esc(b.pdf_name || b.stem)}</span>
              <span class="corpus-book-meta">${esc(st)}</span>
            </div>
          `;
        }).join("") + (books.length > 12 ? `<div class="corpus-book-meta" style="padding-left:4px;">외 ${books.length - 12}권</div>` : "");
      }
    }

    // Step 2 gating
    const examCard = $("examStepCard");
    if (examCard) examCard.classList.toggle("disabled", !ready || isIndexing);
    const examPill = $("examStepPill");
    if (examPill) {
      examPill.className = `corpus-status-pill ${ready ? "ready" : "idle"}`;
      examPill.textContent = ready ? "준비됨" : "DB 필요";
    }
    if ($("examDropTitle")) {
      $("examDropTitle").textContent = ready
        ? "시험지 PDF를 여기에 끌어다 놓거나 클릭하세요"
        : "먼저 위에서 부교재 PDF로 교재 DB를 구성하세요";
    }
    if ($("examDropDesc")) {
      $("examDropDesc").textContent = ready
        ? "학교 내신 시험지 · 모의고사 PDF 지원 (최대 250MB)"
        : "교재 DB가 준비되면 시험지를 올려 출처 일치율을 확인할 수 있습니다";
    }
    const pickBtn = $("pickFileBtn");
    if (pickBtn) pickBtn.disabled = !ready || isIndexing;

    const resetBtn = $("resetCorpusBtn");
    if (resetBtn) resetBtn.disabled = isIndexing || s.status === "running";
  }

  function renderUploadArea(s) {
    const visible = isUploadVisible(s);
    $("uploadSection").style.display = visible ? "flex" : "none";
    if (!visible) return;
    const books = (s.index_info && s.index_info.books) || [];
    $("indexedBooksNote").innerHTML = books.slice(0, 8).map((b) => `<span class="book-chip">${esc(b)}</span>`).join("") +
      (books.length > 8 ? `<span class="book-chip">외 ${books.length - 8}권</span>` : "");
    renderCorpusCard(s);
  }

  function renderProgress(s) {
    const isRunning = s.status === "running" || s.status === "initializing";
    $("progressSection").style.display = isRunning ? "flex" : "none";
    if (!isRunning) return;

    const phases = s.phases || [];
    const weights = { render: 0.06, ocr: 0.28, solve: 0.22, ir3: 0.24, match: 0.10, report: 0.10 };
    let totalPct = 0;
    let activePhase = null;
    for (const p of phases) {
      const w = weights[p.id] || 0.15;
      if (p.status === "done" || p.status === "skipped") totalPct += w;
      else if (p.status === "running") {
        activePhase = p;
        totalPct += w * (p.total > 0 ? Math.min(1, p.completed / p.total) : 0.35);
      }
    }
    const pct = Math.max(4, Math.min(99, Math.round(totalPct * 100)));
    $("progressBarFill").style.width = `${pct}%`;

    const curTitle = activePhase
      ? `${activePhase.title} 중${activePhase.total > 0 ? ` (${activePhase.completed}/${activePhase.total})` : ""}`
      : "시험지 분석 준비 중";
    $("progressTitle").textContent = curTitle;
    $("progressMeta").textContent = `${pct}% · ${fmtClock(s.elapsed_sec)}`;

    $("stepCrumbs").innerHTML = phases.map((p) => {
      const cls = p.status === "running" ? "active" : (p.status === "done" || p.status === "skipped" ? "done" : "");
      const count = p.status === "running" && p.total > 0 ? ` ${p.completed}/${p.total}` : "";
      return `<span class="crumb ${cls}"><span class="crumb-dot"></span>${esc(p.title)}${count}</span>`;
    }).join("");
  }

  function renderItemsPage(s, stats) {
    const show = !isUploadVisible(s) && s.status !== "idle" && currentPage === "items";
    $("itemsPage").style.display = show ? "flex" : "none";
    if (!show) return;

    const cfg = s.config || {};
    $("reportTitle").textContent = cfg.exam_name || "시험지 분석 결과";

    const exec = s.executive_report;
    if (exec && exec.headline) {
      $("summaryHeadline").style.display = "";
      $("summaryHeadline").textContent = exec.headline;
    } else {
      $("summaryHeadline").style.display = "none";
    }

    $("metricsGrid").innerHTML = `
      <div class="metric-box highlight">
        <span class="metric-label">출처 일치율</span>
        <span class="metric-val">${stats.matchRate}%</span>
        <span class="metric-sub">${stats.matched} / ${stats.items.length}문항</span>
      </div>
      <div class="metric-box">
        <span class="metric-label">단일 · 조합</span>
        <span class="metric-val">${stats.counts.SINGLE_SOURCE}<span style="font-size:13px;font-weight:500;color:var(--ink-3);"> / ${stats.counts.MULTI_SOURCE_COMBO}</span></span>
        <span class="metric-sub">자체 ${stats.counts.ORIGINAL_OR_UNKNOWN}문항</span>
      </div>
      <div class="metric-box">
        <span class="metric-label">평균 논리 보존도</span>
        <span class="metric-val">${stats.avgLogic}%</span>
        <span class="metric-sub">핵심 풀이 유지</span>
      </div>
      <div class="metric-box">
        <span class="metric-label">평균 표면 계승도</span>
        <span class="metric-val">${stats.avgSurface}%</span>
        <span class="metric-sub">조건·수식 유사</span>
      </div>
    `;

    // Compact 2-chart ztd-charts strip once verdicts exist
    const hasVerdicts = stats.items.some((it) => Boolean(it.verdict));
    $("itemsChartsStrip").style.display = hasVerdicts ? "grid" : "none";
    if (hasVerdicts) {
      const verdictData = [
        { type: "단일 출처", count: stats.counts.SINGLE_SOURCE },
        { type: "조합 변형", count: stats.counts.MULTI_SOURCE_COMBO },
        { type: "보편 유형", count: stats.counts.UNIVERSAL_TYPE },
        { type: "자체 출제", count: stats.counts.ORIGINAL_OR_UNKNOWN },
      ].filter((d) => d.count > 0);

      renderChartSafe("chartOverviewMix", {
        type: "segmented",
        data: verdictData,
        encoding: { label: "type", value: "count" },
        options: { highlight: "단일 출처", unit: "문항", height: 150, animateOnView: false },
        card: {
          title: "출처 판정 구성",
          subtitle: `전체 ${stats.items.length}문항 기준`,
          takeaway: stats.matched > 0
            ? `전체 문항의 ${stats.matchRate}%가 등록 부교재와 직접 연계됨`
            : "부교재와 직접 일치하는 문항이 아직 없음",
        },
      });

      const books = s.book_summary || [];
      if (books.length > 0) {
        const bookData = books.slice(0, 5).map((b) => ({
          book: shortBookName(b.doc_id),
          count: b.count,
        }));
        const unm = Math.max(0, stats.items.length - stats.matched);
        if (unm > 0) bookData.push({ book: "미특정 / 자체", count: unm });

        renderChartSafe("chartOverviewBooks", {
          type: "bar",
          data: bookData,
          encoding: { x: "book", y: "count" },
          options: { orientation: "horizontal", highlight: bookData[0].book, unit: "문항", height: 180, animateOnView: false },
          card: {
            title: "출처 교재별 문항 수",
            subtitle: "매칭 확정 기준",
            takeaway: `${shortBookName(books[0].doc_id)} 비중이 ${books[0].pct_of_exam}%로 가장 높음`,
          },
        });
      } else if (stats.domainRows.length > 0) {
        renderChartSafe("chartOverviewBooks", {
          type: "bar",
          data: stats.domainRows.slice(0, 5),
          encoding: { x: "domain", y: "total" },
          options: { orientation: "horizontal", highlight: "max", unit: "문항", height: 180, animateOnView: false },
          card: {
            title: "주요 출제 단원",
            subtitle: "단원별 문항 수",
            takeaway: `${stats.domainRows[0].domain} 단원이 ${stats.domainRows[0].total}문항으로 최다 출제`,
          },
        });
      } else {
        renderChartSafe("chartOverviewBooks", null);
      }
    }

    // Filter pills
    const pills = [
      { key: "ALL", label: "전체" },
      { key: "SINGLE_SOURCE", label: "단일 출처" },
      { key: "MULTI_SOURCE_COMBO", label: "조합 변형" },
      { key: "UNIVERSAL_TYPE", label: "보편 유형" },
      { key: "ORIGINAL_OR_UNKNOWN", label: "자체 출제" },
    ];
    $("filterPills").innerHTML = pills
      .map((p) => `
        <button class="filter-pill ${filterVerdict === p.key ? "active" : ""}" data-filter="${p.key}" type="button">
          ${p.label} <span class="pill-num">${stats.counts[p.key]}</span>
        </button>
      `)
      .join("");
    $("filterPills").querySelectorAll(".filter-pill").forEach((el) => {
      el.addEventListener("click", () => {
        filterVerdict = el.getAttribute("data-filter");
        lastRenderedItemsHash = "";
        renderItemsPage(state, computeAnalytics(state));
      });
    });

    $("toggleAllBtn").textContent = allExpanded ? "모두 접기" : "모두 펼치기";
    renderQuestionList(stats.items);
  }

  function renderExecutivePage(s, stats) {
    const show = !isUploadVisible(s) && s.status !== "idle" && currentPage === "report";
    $("execPage").style.display = show ? "flex" : "none";
    if (!show) return;

    const cfg = s.config || {};
    const exec = s.executive_report;
    const books = s.book_summary || [];

    $("execHeadline").textContent = (exec && exec.headline)
      ? exec.headline
      : (s.status === "running" ? "시험지 전체 총평을 작성하고 있습니다..." : `${cfg.exam_name || "시험지"} 출제 경향 총평`);

    const topBookLabel = books.length ? `최다 출처: ${books[0].doc_id} (${books[0].count}문항)` : "특정 출처 없음";
    $("execSubmeta").textContent = `${cfg.exam_name || ""} · 총 ${stats.items.length}문항 분석 · ${topBookLabel}`;

    $("execKpiRow").innerHTML = `
      <div class="exec-kpi accent">
        <span class="exec-kpi-label">부교재 연계율</span>
        <span class="exec-kpi-val">${stats.matchRate}%</span>
        <span class="exec-kpi-desc">${stats.items.length}문항 중 ${stats.matched}문항 특정</span>
      </div>
      <div class="exec-kpi">
        <span class="exec-kpi-label">평균 논리 보존도</span>
        <span class="exec-kpi-val">${stats.avgLogic}%</span>
        <span class="exec-kpi-desc">핵심 풀이 발상 유지 비율</span>
      </div>
      <div class="exec-kpi">
        <span class="exec-kpi-label">평균 표면 계승도</span>
        <span class="exec-kpi-val">${stats.avgSurface}%</span>
        <span class="exec-kpi-desc">조건·수식 표현 유사도</span>
      </div>
      <div class="exec-kpi">
        <span class="exec-kpi-label">자체·고변형 문항</span>
        <span class="exec-kpi-val">${stats.counts.ORIGINAL_OR_UNKNOWN + stats.counts.MULTI_SOURCE_COMBO}문항</span>
        <span class="exec-kpi-desc">자체 ${stats.counts.ORIGINAL_OR_UNKNOWN} · 조합 ${stats.counts.MULTI_SOURCE_COMBO}</span>
      </div>
    `;

    // Render 4 ztd-charts analytical cards
    const verdictData = [
      { label: "단일 출처", count: stats.counts.SINGLE_SOURCE },
      { label: "조합 변형", count: stats.counts.MULTI_SOURCE_COMBO },
      { label: "보편 유형", count: stats.counts.UNIVERSAL_TYPE },
      { label: "자체 출제", count: stats.counts.ORIGINAL_OR_UNKNOWN },
    ].filter((d) => d.count > 0);

    renderChartSafe("execChartVerdict", verdictData.length ? {
      type: "donut",
      data: verdictData,
      encoding: { label: "label", value: "count" },
      options: {
        highlight: "단일 출처",
        centerLabel: "전체 문항",
        unit: "문항",
        height: 240,
        animateOnView: false,
      },
      card: {
        number: "01",
        title: "판정 유형 분포",
        subtitle: "문항별 출처 판정 결과",
        takeaway: (exec && exec.chart_takeaways && exec.chart_takeaways.verdict)
          || `단일 출처 ${stats.counts.SINGLE_SOURCE}문항, 조합 변형 ${stats.counts.MULTI_SOURCE_COMBO}문항`,
      },
    } : null);

    if (stats.domainRows.length > 0) {
      renderChartSafe("execChartDomain", {
        type: "bar",
        data: stats.domainRows,
        encoding: { x: "domain", y: ["matched", "total"] },
        options: {
          orientation: "horizontal",
          layout: "grouped",
          highlight: "matched",
          unit: "문항",
          height: 240,
          animateOnView: false,
        },
        card: {
          number: "02",
          title: "단원별 출제 및 출처 일치",
          subtitle: "단원별 출처 특정 vs 전체 문항",
          legend: [
            { label: "출처 일치", color: "accent" },
            { label: "전체 출제", color: "dim" },
          ],
          takeaway: (exec && exec.chart_takeaways && exec.chart_takeaways.domain)
            || `${stats.domainRows[0].domain} 단원이 ${stats.domainRows[0].total}문항으로 비중이 가장 큼`,
        },
      });
    } else {
      renderChartSafe("execChartDomain", null);
    }

    if (stats.scatterRows.length > 0) {
      renderChartSafe("execChartScatter", {
        type: "scatter",
        data: stats.scatterRows,
        encoding: { x: "surface", y: "logic", series: "verdict", label: "label" },
        options: {
          xLabel: "표면 계승도 (%)",
          yLabel: "논리 보존도 (%)",
          xFormat: "percent",
          format: "percent",
          xDomain: [0, 100],
          yDomain: [0, 100],
          refLines: { x: 60, y: 60 },
          quadrants: ["발상 차용형", "수치 변형형", "자체 출제", "표면 유사형"],
          highlight: "단일 출처",
          height: 250,
          animateOnView: false,
        },
        card: {
          number: "03",
          title: "표면 계승도 vs 논리 보존도",
          subtitle: "우상단: 수치 변형 · 좌상단: 발상 차용형 변형",
          takeaway: (exec && exec.chart_takeaways && exec.chart_takeaways.scatter)
            || `출처 특정 문항 평균 표면 ${stats.avgSurface}% · 논리 ${stats.avgLogic}%`,
        },
      });
    } else {
      renderChartSafe("execChartScatter", null);
    }

    if (stats.opRows.length > 0) {
      renderChartSafe("execChartOps", {
        type: "lollipop",
        data: stats.opRows,
        encoding: { label: "op", value: "count" },
        options: {
          orientation: "horizontal",
          highlight: "max",
          unit: "회",
          height: 250,
          animateOnView: false,
        },
        card: {
          number: "04",
          title: "주요 변형 방식 빈도",
          subtitle: "LLM 변형 연산자 진단 집계",
          takeaway: (exec && exec.chart_takeaways && exec.chart_takeaways.operators)
            || `'${stats.opRows[0].op}' 변형이 ${stats.opRows[0].count}회로 가장 빈번함`,
        },
      });
    } else if (stats.items.some((it) => it.confidence !== null)) {
      const rankRows = stats.items
        .filter((it) => it.confidence !== null)
        .map((it) => ({ item: it.item_key, score: Math.round(Number(it.confidence) * 100) }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 12);
      renderChartSafe("execChartOps", {
        type: "lollipop",
        data: rankRows,
        encoding: { label: "item", value: "score" },
        options: {
          orientation: "horizontal",
          highlight: "max",
          unit: "%",
          height: 250,
          animateOnView: false,
        },
        card: {
          number: "04",
          title: "문항별 출처 유사도 상위",
          subtitle: "종합 매칭 점수 (%)",
          takeaway: `${rankRows[0].item} 문항이 ${rankRows[0].score}%로 가장 높은 유사도를 보임`,
        },
      });
    } else {
      renderChartSafe("execChartOps", null);
    }

    // Editorial prose
    const proseEl = $("execProseCard");
    if (exec) {
      proseEl.innerHTML = `
        <div class="prose-section">
          <h2 class="prose-h">출제 총평</h2>
          <p class="prose-p">${esc(exec.overall_assessment || "")}</p>
        </div>
        <div class="prose-section">
          <h2 class="prose-h">부교재 활용 및 출처 의존도</h2>
          <p class="prose-p">${esc(exec.textbook_dependency_analysis || "")}</p>
        </div>
        <div class="prose-section">
          <h2 class="prose-h">변형 패턴 분석</h2>
          <p class="prose-p">${esc(exec.transformation_style_analysis || "")}</p>
        </div>
        <div class="prose-section">
          <h2 class="prose-h">단원 구성 및 변별 포인트</h2>
          <p class="prose-p">${esc(exec.domain_balance_analysis || "")}</p>
        </div>
      `;
    } else {
      proseEl.innerHTML = `<div class="empty-state" style="border:none;">분석이 완료되면 시험지 전체에 대한 심층 총평이 여기에 작성됩니다.</div>`;
    }

    // Notable items (click jumps to that item on Page 1!)
    const notable = (exec && exec.notable_items) || [];
    $("execNotableCard").innerHTML = `
      <div class="prose-section">
        <h2 class="prose-h">주목해야 할 핵심 문항</h2>
        ${notable.length ? `
          <div class="notable-list" style="margin-top:6px;">
            ${notable.map((n) => `
              <div class="notable-item" data-jump-key="${esc(n.item_key)}">
                <div class="notable-head">
                  <span class="notable-key">${esc(n.item_key)}</span>
                  <span class="notable-tag">${esc(n.tag || "핵심")}</span>
                </div>
                <div class="notable-comment">${esc(n.comment || "")}</div>
              </div>
            `).join("")}
          </div>
        ` : `<p class="prose-p" style="color:var(--ink-3);">핵심 문항을 선별하는 중입니다.</p>`}
      </div>
    `;
    $("execNotableCard").querySelectorAll("[data-jump-key]").forEach((el) => {
      el.addEventListener("click", () => {
        const key = el.getAttribute("data-jump-key");
        filterVerdict = "ALL";
        searchQuery = "";
        $("searchInput").value = "";
        expandedKeys.add(key);
        lastRenderedItemsHash = "";
        navigatePage("items");
      });
    });

    // Study strategies
    const strategies = (exec && exec.study_strategy) || [];
    $("execStrategyCard").innerHTML = `
      <div class="prose-section">
        <h2 class="prose-h">내신 대비 전략</h2>
        ${strategies.length ? `
          <ol class="strategy-list" style="margin-top:6px;">
            ${strategies.map((st, idx) => `
              <li>
                <span class="strategy-num">${idx + 1}</span>
                <span>${esc(st)}</span>
              </li>
            `).join("")}
          </ol>
        ` : `<p class="prose-p" style="color:var(--ink-3);">대비 전략을 정리하는 중입니다.</p>`}
      </div>
    `;

    renderMath($("execPage"));
  }

  function renderQuestionList(allItems) {
    const q = searchQuery.trim().toLowerCase();
    const filtered = allItems.filter((it) => {
      if (filterVerdict !== "ALL" && it.verdict !== filterVerdict) return false;
      if (!q) return true;
      const hay = [
        it.item_key,
        it.domain || "",
        it.problem_text || "",
        (it.primary_sources || []).map((x) => `${x.doc_id} ${x.item_key}`).join(" "),
        (it.transformation_diff && it.transformation_diff.operators ? it.transformation_diff.operators.join(" ") : ""),
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });

    const sig = JSON.stringify([
      filterVerdict,
      q,
      Array.from(expandedKeys).sort(),
      filtered.map((it) => [
        it.item_key,
        it.stage,
        it.verdict,
        it.confidence,
        it.domain,
        it.transformation_diff ? it.transformation_diff.summary : "",
      ]),
    ]);
    if (sig === lastRenderedItemsHash) return;
    lastRenderedItemsHash = sig;

    const listEl = $("questionList");
    if (!allItems.length) {
      listEl.innerHTML = `<div class="empty-state">시험지 문항을 인식하는 중입니다. 완료되는 문항부터 여기에 바로 표시됩니다.</div>`;
      return;
    }
    if (!filtered.length) {
      listEl.innerHTML = `<div class="empty-state">조건에 맞는 문항이 없습니다.</div>`;
      return;
    }

    listEl.innerHTML = filtered.map((it) => buildQuestionCardHtml(it)).join("");
    listEl.querySelectorAll(".q-row").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-key");
        if (expandedKeys.has(key)) expandedKeys.delete(key);
        else expandedKeys.add(key);
        lastRenderedItemsHash = "";
        renderQuestionList(allItems);
      });
    });

    renderMath(listEl);
  }

  function buildQuestionCardHtml(it) {
    const isOpen = expandedKeys.has(it.item_key);
    const hasVerdict = Boolean(it.verdict);
    const isConfirmed = it.verdict === "SINGLE_SOURCE" || it.verdict === "MULTI_SOURCE_COMBO";
    const badgeCls = hasVerdict ? it.verdict : "pending";
    const badgeText = hasVerdict
      ? (VERDICT_META[it.verdict]?.label || it.verdict)
      : (STAGE_LABEL[it.stage] || "분석 중");

    const sources = it.primary_sources || [];
    let srcMainHtml = `<span class="q-source-main muted-src">출처 대조 중...</span>`;
    if (hasVerdict) {
      if (isConfirmed && sources.length) {
        const text = sources.map((s) => `${s.doc_id} · ${s.item_key}`).join(" + ");
        srcMainHtml = `<span class="q-source-main" title="${esc(text)}">${esc(text)}</span>`;
      } else if (sources.length) {
        const text = `${sources[0].doc_id} · ${sources[0].item_key}`;
        srcMainHtml = `<span class="q-source-main muted-src" title="${esc(text)}">가장 유사: ${esc(text)}</span>`;
      } else {
        srcMainHtml = `<span class="q-source-main muted-src">일치하는 교재 문항 없음</span>`;
      }
    }

    const ops = (it.transformation_diff && it.transformation_diff.operators) ? it.transformation_diff.operators.slice(0, 2) : [];
    const tagsHtml = [
      ...ops.map((op) => `<span class="op-tag">${esc(op.replaceAll("_", " "))}</span>`),
      it.domain ? `<span class="domain-tag">${esc(it.domain)}</span>` : "",
    ].join("");

    const confPct = pctInt(it.confidence);
    const high = isConfirmed && confPct !== null && confPct >= 65;
    const scoreHtml = confPct !== null
      ? `
        <span class="score-pct ${high ? "high" : ""}">${confPct}%</span>
        <span class="mini-bar"><span class="mini-bar-fill ${high ? "high" : ""}" style="width:${Math.min(100, confPct)}%;"></span></span>
      `
      : `<span class="score-pct" style="color:var(--ink-3);font-weight:500;">-</span>`;

    const previewText = (it.problem_text || "").replace(/\s+/g, " ").trim().slice(0, 140);

    return `
      <article class="q-card ${isOpen ? "open" : ""}">
        <button class="q-row" type="button" data-key="${esc(it.item_key)}" aria-expanded="${isOpen}">
          <span class="q-num">${esc(it.item_key)}</span>
          <span class="q-badge-col"><span class="verdict-badge ${esc(badgeCls)}">${esc(badgeText)}</span></span>
          <span class="q-source-col">
            ${srcMainHtml}
            ${tagsHtml ? `<span class="q-source-tags">${tagsHtml}</span>` : ""}
          </span>
          <span class="q-preview-col">${esc(previewText)}</span>
          <span class="q-score-col">${scoreHtml}</span>
          <span class="chevron" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>
          </span>
        </button>
        ${isOpen ? buildDetailHtml(it) : ""}
      </article>
    `;
  }

  function buildDetailHtml(it) {
    const diff = it.transformation_diff;
    const diffHtml = diff ? `
      <div class="diff-callout">
        <div class="diff-callout-top">
          <span class="diff-callout-title">변형 포인트 요약</span>
          <span class="q-source-tags">${(diff.operators || []).map((op) => `<span class="op-tag" style="background:#fff;border:1px solid var(--orange-border);color:var(--orange-ink);">${esc(op.replaceAll("_", " "))}</span>`).join("")}</span>
        </div>
        <div class="diff-summary">${esc(diff.summary || "")}</div>
        <div class="diff-grid">
          <div><strong style="color:var(--ink);">표면 변화</strong> · ${esc(diff.surface_changes || "-")}</div>
          <div><strong style="color:var(--ink);">논리 변화</strong> · ${esc(diff.logic_changes || "-")}</div>
        </div>
      </div>
    ` : "";

    const choicesHtml = (it.choices && it.choices.length)
      ? `<div class="choices-list">${it.choices.map((c) => `<span>${esc(c)}</span>`).join("")}</div>`
      : "";

    const examSolHtml = it.solution_text
      ? `
        <details class="sub-fold">
          <summary>${it.solution_generated ? "자동 생성된 풀이 보기" : "풀이 보기"}</summary>
          <div class="sub-fold-content">${esc(it.solution_text)}</div>
        </details>
      `
      : "";

    const srcDetails = it.source_details || [];
    const rightColHtml = srcDetails.length
      ? srcDetails.map((sd, idx) => {
          const sPct = pctInt(sd.surface_score);
          const lPct = pctInt(sd.logic_score);
          const fPct = pctInt(sd.final_score);
          return `
            <div class="problem-box source-box">
              <div class="problem-box-head">
                <span class="box-tag">${srcDetails.length > 1 ? `출처 교재 ${idx + 1}` : "출처 교재 원본"} · ${esc(sd.doc_id)}</span>
                <span class="box-meta">${esc(sd.item_key)} · 종합 ${fPct ?? "-"}% (표면 ${sPct ?? "-"}% · 논리 ${lPct ?? "-"}%)</span>
              </div>
              <div class="math-body">${esc(sd.problem_text || "(원본 문항 텍스트 없음)")}</div>
              ${sd.solution_text ? `
                <details class="sub-fold">
                  <summary>원본 해설 보기</summary>
                  <div class="sub-fold-content">${esc(sd.solution_text)}</div>
                </details>
              ` : ""}
            </div>
          `;
        }).join("")
      : `
        <div class="problem-box">
          <div class="problem-box-head"><span class="box-tag">출처 교재</span></div>
          <div style="color:var(--ink-3);font-size:13px;padding:12px 0;">일치하는 출처 후보가 없습니다.</div>
        </div>
      `;

    const topCands = (it.top_candidates || []).slice(0, 3);
    const otherCandsHtml = topCands.length > 1
      ? `
        <details class="sub-fold" style="border-top:none;padding-top:0;">
          <summary>다른 유사 후보 보기 (Top ${topCands.length})</summary>
          <div class="cand-list">
            ${topCands.map((c, idx) => `
              <div class="cand-item">
                <span><strong style="color:var(--ink-3);margin-right:6px;">#${idx + 1}</strong><strong>${esc(c.doc_id)}</strong> · ${esc(c.item_key)}</span>
                <span class="cand-scores">종합 ${pctInt(c.final_score)}% · 표면 ${pctInt(c.surface_score)}% · 논리 ${pctInt(c.logic_score)}%</span>
              </div>
            `).join("")}
          </div>
        </details>
      `
      : "";

    return `
      <div class="q-detail">
        ${diffHtml}
        <div class="compare-grid">
          <div class="problem-box">
            <div class="problem-box-head">
              <span class="box-tag">시험지 문항 · ${esc(it.item_key)}</span>
              <span class="box-meta">${it.pages && it.pages.length ? `p.${esc(it.pages.join(","))}` : ""}${it.answer ? ` · 정답 ${esc(it.answer)}` : ""}</span>
            </div>
            <div class="math-body">${esc(it.problem_text || "(본문 없음)")}</div>
            ${choicesHtml}
            ${examSolHtml}
          </div>
          <div style="display:flex;flex-direction:column;gap:12px;">
            ${rightColHtml}
          </div>
        </div>
        ${otherCandsHtml}
      </div>
    `;
  }

  // ------------------------------------------------------------------
  // PAGE 3: Exam Design DNA & Interactive Variant Study Studio
  // ------------------------------------------------------------------

  function _normalizeAnswer(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/\$/g, "")
      .replace(/\\,/g, "")
      .replace(/\s+/g, "")
      .replace(/^정답[:：]?/i, "")
      .trim()
      .toLowerCase();
  }

  function _extractChoiceMarker(str) {
    const m = String(str || "").match(/[①②③④⑤]/);
    return m ? m[0] : "";
  }

  function _isAnswerCorrect(prob, userVal) {
    const uNorm = _normalizeAnswer(userVal);
    const aNorm = _normalizeAnswer(prob.answer);
    if (!uNorm || !aNorm) return false;
    if (uNorm === aNorm) return true;
    if (prob.question_format === "multiple_choice") {
      const uMark = _extractChoiceMarker(userVal);
      const aMark = _extractChoiceMarker(prob.answer);
      if (uMark && aMark && uMark === aMark) return true;
      // Check if user selected choice text matches answer value
      const strippedU = _normalizeAnswer(String(userVal).replace(/[①②③④⑤]/g, ""));
      const strippedA = _normalizeAnswer(String(prob.answer).replace(/[①②③④⑤]/g, ""));
      if (strippedU && strippedA && strippedU === strippedA) return true;
      // Map number 1~5 to ①~⑤
      const numMap = { "1": "①", "2": "②", "3": "③", "4": "④", "5": "⑤" };
      if (numMap[aNorm] && uMark === numMap[aNorm]) return true;
    }
    return false;
  }

  function _syncStudyLocalStorage(studySet) {
    const key = studySet ? `preimage_study::${studySet.exam_name || ""}::${studySet.generated_at || ""}` : "";
    if (!key) {
      studyStorageKey = "";
      studyLocal = {};
      return;
    }
    if (key === studyStorageKey) return;
    studyStorageKey = key;
    try {
      studyLocal = JSON.parse(localStorage.getItem(key) || "{}") || {};
    } catch (_) {
      studyLocal = {};
    }
    studyActiveIdx = 0;
  }

  function _saveStudyLocal() {
    if (!studyStorageKey) return;
    try {
      localStorage.setItem(studyStorageKey, JSON.stringify(studyLocal));
    } catch (_) {}
  }

  function _getProbState(pid) {
    if (!studyLocal[pid]) {
      studyLocal[pid] = { selected: "", input: "", checked: false, correct: false, showHint: false, showSolution: false };
    }
    return studyLocal[pid];
  }

  async function triggerStudyGeneration() {
    const count = Number($("studyCountSelect").value || 8);
    const difficulty = $("studyDiffSelect").value || "balanced";
    const focusDomain = $("studyDomainSelect").value || null;
    const focusBook = $("studyBookSelect").value || null;

    showError("");
    try {
      const res = await fetch("/api/study/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          count,
          difficulty_profile: difficulty,
          focus_domain: focusDomain,
          focus_book: focusBook,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showError(data.error || "예상 변형 문제 생성 요청에 실패했습니다.");
        return;
      }
      studyWrongOnly = false;
      studyActiveIdx = 0;
      lastStudyRenderHash = "";
    } catch (err) {
      showError("서버 요청 오류: " + err.message);
    }
  }

  function renderStudyPage(s) {
    const show = !isUploadVisible(s) && s.status !== "idle" && currentPage === "study";
    $("studyPage").style.display = show ? "flex" : "none";
    if (!show) return;

    const dna = s.exam_dna || (s.study_set && s.study_set.dna) || null;
    const studySet = s.study_set || null;
    const problems = (studySet && studySet.problems) || [];
    const studyStatus = s.study_status || (problems.length ? "ready" : "idle");
    const prog = s.study_progress || {};
    const canGenerate = Boolean(s.index_info && s.index_info.upload_enabled) && !window.__INITIAL_STATE__;

    _syncStudyLocalStorage(studySet);

    // 1) DNA Hero
    if (dna) {
      $("dnaName").textContent = dna.dna_name || "시험 출제 설계 DNA";
      $("dnaTagline").textContent = dna.dna_tagline || "";
      const axes = dna.mutation_axes || {};
      $("dnaAxesChips").innerHTML = `
        <div class="metric-box highlight">
          <span class="metric-label">목표 논리 보존</span>
          <span class="metric-val">${axes.target_logic_preservation ?? 70}%</span>
          <span class="metric-sub">핵심 발상 유지</span>
        </div>
        <div class="metric-box">
          <span class="metric-label">목표 표면 계승</span>
          <span class="metric-val">${axes.target_surface_inheritance ?? 60}%</span>
          <span class="metric-sub">외형 변형 폭</span>
        </div>
      `;

      const recipes = dna.killer_recipes || [];
      if (recipes.length) {
        $("dnaRecipes").style.display = "flex";
        $("dnaRecipes").innerHTML = recipes.map((r) => `<span class="recipe-chip">✦ ${esc(r)}</span>`).join("");
      } else {
        $("dnaRecipes").style.display = "none";
      }

      // 2 ztd-charts for DNA profile
      const opsData = (dna.operator_profile || []).slice(0, 6).map((o) => ({
        op: o.operator,
        intensity: o.intensity,
      }));
      const domData = (dna.domain_weights || []).slice(0, 6).map((d) => ({
        domain: d.domain,
        weight: d.weight_pct,
      }));
      $("dnaChartsStrip").style.display = (opsData.length || domData.length) ? "grid" : "none";
      renderChartSafe("dnaChartOperators", opsData.length ? {
        type: "bar",
        data: opsData,
        encoding: { x: "op", y: "intensity" },
        options: { orientation: "horizontal", highlight: "max", unit: "점", height: 195, animateOnView: false },
        card: {
          number: "DNA 01",
          title: "변형 연산자 강도 프로파일",
          subtitle: "기출에서 추출한 변형 가중치 (0~100)",
          takeaway: `'${opsData[0].op}' 변형이 최우선 출제 패턴`,
        },
      } : null);

      renderChartSafe("dnaChartDomains", domData.length ? {
        type: "bar",
        data: domData,
        encoding: { x: "domain", y: "weight" },
        options: { orientation: "horizontal", highlight: "max", format: "percent", height: 195, animateOnView: false },
        card: {
          number: "DNA 02",
          title: "단원별 출제 DNA 배분",
          subtitle: "예상 변형 세트 목표 비중 (%)",
          takeaway: `${domData[0].domain} 단원이 ${domData[0].weight}%로 가장 큰 비중`,
        },
      } : null);
    } else {
      $("dnaName").textContent = "시험 출제 설계 DNA 추출 대기";
      $("dnaTagline").textContent = "총평 리포트와 출처 분석이 완료되면 출제자의 변형 DNA가 자동으로 정리됩니다.";
      $("dnaAxesChips").innerHTML = "";
      $("dnaRecipes").style.display = "none";
      $("dnaChartsStrip").style.display = "none";
    }

    // 2) Controls bar (populate source books & domains cleanly once)
    $("studioControlBar").style.display = canGenerate ? "flex" : "none";
    if (canGenerate) {
      const bookSel = $("studyBookSelect");
      const books = (s.book_summary || []).map((b) => b.doc_id);
      const allIndexedBooks = (s.index_info && s.index_info.books) || [];
      const uniqueBooks = Array.from(new Set([...books, ...allIndexedBooks]));
      const bookOpts = [`<option value="">출처 교재 비중 유지 (${books.length ? shortBookName(books[0]) : "전체"})</option>`].concat(
        uniqueBooks.map((b) => `<option value="${esc(b)}">${esc(shortBookName(b))}</option>`)
      ).join("");
      if (bookSel.dataset.rendered !== bookOpts) {
        bookSel.innerHTML = bookOpts;
        bookSel.dataset.rendered = bookOpts;
      }

      const domSel = $("studyDomainSelect");
      const dnaDoms = (dna && dna.domain_weights ? dna.domain_weights.map((d) => d.domain) : []);
      const domOpts = [`<option value="">시험지 비율 유지</option>`].concat(
        dnaDoms.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`)
      ).join("");
      if (domSel.dataset.rendered !== domOpts) {
        domSel.innerHTML = domOpts;
        domSel.dataset.rendered = domOpts;
      }

      const genBtn = $("generateStudyBtn");
      genBtn.disabled = studyStatus === "generating" || s.status === "running";
      genBtn.textContent = studyStatus === "generating"
        ? "변형 문제 생성 중..."
        : (problems.length ? "새 예상 변형 세트 생성" : "출처 부교재에서 변형 문제 생성");
    }

    // 3) Generation progress bar
    const isGen = studyStatus === "generating";
    $("studyProgressCard").style.display = isGen ? "flex" : "none";
    if (isGen) {
      const tot = Math.max(1, Number(prog.total || 8));
      const cur = Number(prog.completed || 0);
      const pct = Math.max(6, Math.min(98, Math.round((cur / tot) * 100)));
      $("studyProgressTitle").textContent = prog.message || "출처 부교재 시드에서 변형 문제를 생성하고 있어요...";
      $("studyProgressMeta").textContent = `${cur} / ${tot}문항`;
      $("studyProgressFill").style.width = `${pct}%`;
    }
    if (studyStatus === "error" && prog.error) {
      showError("변형 문제 생성 실패: " + prog.error);
    }

    // 4) Interactive Practice Studio
    if (!problems.length) {
      $("studyPracticeWrap").style.display = "none";
      $("studyEmptyState").style.display = isGen ? "none" : "block";
      return;
    }

    $("studyEmptyState").style.display = "none";
    $("studyPracticeWrap").style.display = "flex";
    renderStudyProblems(problems);
  }

  function renderStudyProblems(problems) {
    let checkedCnt = 0;
    let correctCnt = 0;
    for (const p of problems) {
      const ps = _getProbState(p.problem_id);
      if (ps.checked) {
        checkedCnt += 1;
        if (ps.correct) correctCnt += 1;
      }
    }
    const acc = checkedCnt ? Math.round((correctCnt / checkedCnt) * 100) : 0;
    $("studyScoreStats").innerHTML = `
      <span>풀이 <strong>${checkedCnt}</strong> / ${problems.length}문항</span>
      <span>정답 <strong>${correctCnt}</strong>문항${checkedCnt ? ` (${acc}%)` : ""}</span>
    `;
    $("studyWrongOnlyBtn").classList.toggle("btn-primary", studyWrongOnly);
    $("studyViewModeBtn").textContent = studyAllMode ? "한 문항씩 풀기" : "전체 펼치기";

    const visibleProblems = studyWrongOnly
      ? problems.filter((p) => {
          const ps = _getProbState(p.problem_id);
          return ps.checked && !ps.correct;
        })
      : problems;

    if (studyActiveIdx >= visibleProblems.length) studyActiveIdx = Math.max(0, visibleProblems.length - 1);

    // Navigator strip
    $("studyNavStrip").innerHTML = visibleProblems.map((p, idx) => {
      const ps = _getProbState(p.problem_id);
      const stCls = ps.checked ? (ps.correct ? "st-correct" : "st-wrong") : "";
      const activeCls = (!studyAllMode && idx === studyActiveIdx) ? "active" : "";
      return `<button class="p-nav-pill ${stCls} ${activeCls}" type="button" data-nav-idx="${idx}">${esc(p.problem_id)}</button>`;
    }).join("");

    $("studyNavStrip").querySelectorAll("[data-nav-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studyActiveIdx = Number(btn.getAttribute("data-nav-idx"));
        studyAllMode = false;
        lastStudyRenderHash = "";
        renderStudyProblems(problems);
      });
    });

    const toRender = studyAllMode
      ? visibleProblems
      : (visibleProblems.length ? [visibleProblems[studyActiveIdx]] : []);

    const sig = JSON.stringify([
      studyAllMode,
      studyWrongOnly,
      studyActiveIdx,
      toRender.map((p) => [p.problem_id, _getProbState(p.problem_id)]),
    ]);
    if (sig === lastStudyRenderHash) return;
    lastStudyRenderHash = sig;

    const container = $("studyProblemsContainer");
    if (!toRender.length) {
      container.innerHTML = `<div class="empty-state">오답 문항이 없습니다. 완벽하게 풀었어요!</div>`;
      return;
    }

    container.innerHTML = toRender.map((p) => buildStudyCardHtml(p, visibleProblems)).join("");
    wireStudyCardEvents(container, problems, visibleProblems);
    renderMath(container);
  }

  function buildStudyCardHtml(p, visibleProblems) {
    const ps = _getProbState(p.problem_id);
    const opsHtml = (p.dna_operators_applied || [])
      .map((op) => `<span class="op-tag">${esc(op.replaceAll("_", " "))}</span>`)
      .join("");

    let answerUi = "";
    if (p.question_format === "multiple_choice" && (p.choices || []).length) {
      answerUi = `
        <div class="choice-grid">
          ${p.choices.map((ch) => {
            const isSel = ps.selected === ch;
            let cls = isSel ? "selected" : "";
            if (ps.checked) {
              if (_isAnswerCorrect(p, ch)) cls = "is-correct";
              else if (isSel) cls = "is-wrong";
            }
            return `<button class="choice-btn ${cls}" type="button" data-pid="${esc(p.problem_id)}" data-choice="${esc(ch)}"><span>${esc(ch)}</span></button>`;
          }).join("")}
        </div>
      `;
    } else {
      answerUi = `
        <div class="short-answer-row no-print">
          <input class="short-input" type="text" data-short-input="${esc(p.problem_id)}" value="${esc(ps.input || "")}" placeholder="정답을 입력하세요 (예: 24)" />
          <button class="btn btn-primary" type="button" data-check-btn="${esc(p.problem_id)}">채점하기</button>
        </div>
      `;
    }

    const feedbackHtml = ps.checked ? `
      <div class="feedback-banner ${ps.correct ? "correct" : "wrong"}">
        <span>${ps.correct ? "정답입니다! 출제 DNA 변형 의도를 정확히 파악했어요." : `아쉽네요. 정답은 ${esc(p.answer)} 입니다.`}</span>
        ${!ps.showSolution ? `<button class="btn" type="button" style="height:28px;font-size:12px;" data-toggle-sol="${esc(p.problem_id)}">해설 보기</button>` : ""}
      </div>
    ` : "";

    const hintHtml = (ps.showHint && p.hint) ? `
      <div class="hint-box">
        <strong style="color:var(--amber-ink);margin-right:6px;">핵심 발상 힌트</strong>${esc(p.hint)}
      </div>
    ` : "";

    const seedHtml = (p.seed_sources || []).map((s, idx) => `
      <div class="problem-box source-box" style="margin-top:8px;">
        <div class="problem-box-head">
          <span class="box-tag">${p.seed_sources.length > 1 ? `출처 시드 ${idx + 1}` : "출처 부교재 시드"} · ${esc(s.doc_id)}</span>
          <span class="box-meta">${esc(s.item_key)}${s.selection_reason ? ` · ${esc(s.selection_reason)}` : ""}</span>
        </div>
        <div class="math-body" style="font-size:13.5px;">${esc(s.problem_text || "")}</div>
        ${s.solution_text ? `
          <details class="sub-fold">
            <summary>시드 원본 해설 보기</summary>
            <div class="sub-fold-content">${esc(s.solution_text)}</div>
          </details>
        ` : ""}
      </div>
    `).join("");

    const solHtml = ps.showSolution ? `
      <div class="solution-box">
        <div class="problem-box-head">
          <span class="box-tag" style="color:var(--orange-ink);">정답 및 단계별 해설</span>
          <span class="box-meta">최종 정답: <strong style="color:var(--ink);">${esc(p.answer)}</strong></span>
        </div>
        <div class="math-body" style="font-size:13.5px;">${esc(p.solution_text || "")}</div>
        ${p.common_trap ? `<div class="trap-note"><strong style="color:var(--orange-ink);margin-right:6px;">주의할 함정</strong>${esc(p.common_trap)}</div>` : ""}
        ${seedHtml ? `
          <details class="sub-fold">
            <summary>출처 부교재 원본 시드와 비교하기 (${p.seed_sources.length}개)</summary>
            ${seedHtml}
          </details>
        ` : ""}
      </div>
    ` : "";

    const idxInVis = visibleProblems.findIndex((x) => x.problem_id === p.problem_id);
    const hasPrev = !studyAllMode && idxInVis > 0;
    const hasNext = !studyAllMode && idxInVis >= 0 && idxInVis < visibleProblems.length - 1;

    return `
      <article class="study-card">
        <div class="study-card-top">
          <div class="study-badges">
            <span style="font-size:16px;font-weight:750;letter-spacing:-0.02em;">${esc(p.problem_id)}</span>
            <span class="diff-badge ${esc(p.difficulty)}">${esc(p.difficulty)}</span>
            <span class="domain-tag" style="font-weight:600;color:var(--ink-2);">${esc(p.domain)}</span>
            ${opsHtml}
          </div>
          <span class="box-meta">${p.question_format === "multiple_choice" ? "객관식" : "단답형"}</span>
        </div>

        ${p.dna_rationale ? `
          <div class="dna-rationale-bar">
            <strong>DNA 출제 근거</strong>
            <span>${esc(p.dna_rationale)}</span>
          </div>
        ` : ""}

        <div class="study-problem-body">${esc(p.problem_text)}</div>
        ${answerUi}
        ${feedbackHtml}
        ${hintHtml}
        ${solHtml}

        <div class="study-actions no-print">
          <div class="study-actions-left">
            ${p.question_format === "multiple_choice" ? `<button class="btn btn-primary" type="button" data-check-btn="${esc(p.problem_id)}" ${!ps.selected ? "disabled" : ""}>채점하기</button>` : ""}
            ${p.hint ? `<button class="btn" type="button" data-toggle-hint="${esc(p.problem_id)}">${ps.showHint ? "힌트 숨기기" : "힌트 보기"}</button>` : ""}
            <button class="btn" type="button" data-toggle-sol="${esc(p.problem_id)}">${ps.showSolution ? "해설 접기" : "해설 · 원본 시드"}</button>
          </div>
          <div class="study-actions-right">
            ${hasPrev ? `<button class="btn" type="button" data-step-nav="${idxInVis - 1}">← 이전</button>` : ""}
            ${hasNext ? `<button class="btn" type="button" data-step-nav="${idxInVis + 1}">다음 →</button>` : ""}
          </div>
        </div>
      </article>
    `;
  }

  function wireStudyCardEvents(container, allProblems, visibleProblems) {
    container.querySelectorAll("[data-choice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-pid");
        const ch = btn.getAttribute("data-choice");
        const ps = _getProbState(pid);
        ps.selected = ch;
        ps.checked = false;
        _saveStudyLocal();
        lastStudyRenderHash = "";
        renderStudyProblems(allProblems);
      });
    });

    container.querySelectorAll("[data-short-input]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const pid = inp.getAttribute("data-short-input");
        const ps = _getProbState(pid);
        ps.input = inp.value;
        _saveStudyLocal();
      });
      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          const pid = inp.getAttribute("data-short-input");
          const checkBtn = container.querySelector(`[data-check-btn="${CSS.escape(pid)}"]`);
          if (checkBtn) checkBtn.click();
        }
      });
    });

    container.querySelectorAll("[data-check-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-check-btn");
        const prob = allProblems.find((x) => x.problem_id === pid);
        if (!prob) return;
        const ps = _getProbState(pid);
        const val = prob.question_format === "multiple_choice" ? ps.selected : ps.input;
        if (!String(val || "").trim()) return;
        ps.checked = true;
        ps.correct = _isAnswerCorrect(prob, val);
        if (!ps.correct) ps.showSolution = true;
        _saveStudyLocal();
        lastStudyRenderHash = "";
        renderStudyProblems(allProblems);
      });
    });

    container.querySelectorAll("[data-toggle-hint]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-toggle-hint");
        const ps = _getProbState(pid);
        ps.showHint = !ps.showHint;
        _saveStudyLocal();
        lastStudyRenderHash = "";
        renderStudyProblems(allProblems);
      });
    });

    container.querySelectorAll("[data-toggle-sol]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-toggle-sol");
        const ps = _getProbState(pid);
        ps.showSolution = !ps.showSolution;
        _saveStudyLocal();
        lastStudyRenderHash = "";
        renderStudyProblems(allProblems);
      });
    });

    container.querySelectorAll("[data-step-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studyActiveIdx = Number(btn.getAttribute("data-step-nav"));
        lastStudyRenderHash = "";
        renderStudyProblems(allProblems);
        window.scrollTo({ top: 180, behavior: "smooth" });
      });
    });
  }

  function applyState(next) {
    state = next;
    showError(next.error || "");
    const stats = computeAnalytics(state);
    renderTopbar(state);
    renderUploadArea(state);
    renderProgress(state);
    renderItemsPage(state, stats);
    renderExecutivePage(state, stats);
    renderStudyPage(state);
  }

  // Navigation & Actions
  $("tabItems").addEventListener("click", () => navigatePage("items"));
  $("tabReport").addEventListener("click", () => navigatePage("report"));
  $("tabStudy").addEventListener("click", () => navigatePage("study"));
  if ($("tabCorpus")) $("tabCorpus").addEventListener("click", () => navigatePage("corpus"));
  $("goStudyFromReportBtn").addEventListener("click", () => navigatePage("study"));
  $("brandHomeLink").addEventListener("click", (e) => {
    e.preventDefault();
    navigatePage("items");
  });
  $("printReportBtn").addEventListener("click", () => window.print());
  $("printStudyBtn").addEventListener("click", () => {
    studyAllMode = true;
    lastStudyRenderHash = "";
    if (state && state.study_set) renderStudyProblems(state.study_set.problems || []);
    setTimeout(() => window.print(), 150);
  });
  $("generateStudyBtn").addEventListener("click", () => triggerStudyGeneration());
  $("studyWrongOnlyBtn").addEventListener("click", () => {
    studyWrongOnly = !studyWrongOnly;
    studyActiveIdx = 0;
    lastStudyRenderHash = "";
    if (state && state.study_set) renderStudyProblems(state.study_set.problems || []);
  });
  $("studyViewModeBtn").addEventListener("click", () => {
    studyAllMode = !studyAllMode;
    lastStudyRenderHash = "";
    if (state && state.study_set) renderStudyProblems(state.study_set.problems || []);
  });
  $("studyResetBtn").addEventListener("click", () => {
    studyLocal = {};
    _saveStudyLocal();
    studyWrongOnly = false;
    studyActiveIdx = 0;
    lastStudyRenderHash = "";
    if (state && state.study_set) renderStudyProblems(state.study_set.problems || []);
  });
  $("dismissErrorBtn").addEventListener("click", () => showError(""));

  $("newUploadBtn").addEventListener("click", () => {
    showUploadModal = true;
    if (state) applyState(state);
  });

  $("historySelect").addEventListener("change", (e) => {
    if (e.target.value) loadHistoryReport(e.target.value);
  });

  $("searchInput").addEventListener("input", (e) => {
    searchQuery = e.target.value || "";
    lastRenderedItemsHash = "";
    if (state) renderQuestionList(state.items || []);
  });

  $("toggleAllBtn").addEventListener("click", () => {
    if (!state) return;
    const items = state.items || [];
    allExpanded = !allExpanded;
    expandedKeys.clear();
    if (allExpanded) items.forEach((it) => expandedKeys.add(it.item_key));
    $("toggleAllBtn").textContent = allExpanded ? "모두 접기" : "모두 펼치기";
    lastRenderedItemsHash = "";
    renderQuestionList(items);
  });

  // Dropzone & Global Drag-and-Drop
  const dropzone = $("dropzone");
  const fileInput = $("fileInput");
  const corpusDropzone = $("corpusDropzone");
  const corpusFileInput = $("corpusFileInput");

  dropzone.addEventListener("click", () => {
    if (!corpusReady(state)) return;
    fileInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (corpusReady(state)) fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      uploadPdfFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  // --- Corpus (textbook DB) upload ---
  async function uploadCorpusFile(file) {
    const params = new URLSearchParams();
    const res = await fetch(`/api/corpus/upload?${params.toString()}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/pdf",
        "X-File-Name": encodeURIComponent(file.name),
      },
      body: file,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `${file.name} 업로드 실패`);
  }

  async function uploadCorpusFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (!files.length) {
      showError("PDF 파일만 업로드할 수 있습니다.");
      return;
    }
    showError("");
    try {
      for (const f of files) {
        await uploadCorpusFile(f);
      }
      showUploadModal = true;
    } catch (err) {
      showError("교재 업로드 실패: " + err.message);
    }
  }

  async function resetCorpus() {
    if (!confirm("교재 DB를 초기화할까요? 인덱싱된 교재와 벡터 DB가 모두 삭제됩니다.")) return;
    showError("");
    try {
      const res = await fetch("/api/corpus/reset", { method: "POST" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || "초기화 실패");
    } catch (err) {
      showError("DB 초기화 실패: " + err.message);
    }
  }

  if (corpusDropzone) {
    corpusDropzone.addEventListener("click", () => corpusFileInput.click());
    corpusDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        corpusFileInput.click();
      }
    });
    corpusDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      e.stopPropagation();
      corpusDropzone.classList.add("dragover");
    });
    corpusDropzone.addEventListener("dragleave", (e) => {
      e.stopPropagation();
      corpusDropzone.classList.remove("dragover");
    });
    corpusDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      corpusDropzone.classList.remove("dragover");
      $("dragOverlay").classList.remove("visible");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length) uploadCorpusFiles(files);
    });
  }
  if (corpusFileInput) {
    corpusFileInput.addEventListener("change", () => {
      if (corpusFileInput.files && corpusFileInput.files.length) {
        uploadCorpusFiles(corpusFileInput.files);
        corpusFileInput.value = "";
      }
    });
  }
  if ($("pickCorpusBtn")) {
    $("pickCorpusBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      corpusFileInput.click();
    });
  }
  if ($("resetCorpusBtn")) {
    $("resetCorpusBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      resetCorpus();
    });
  }

  let dragDepth = 0;
  function canAcceptUpload() {
    return Boolean(state && state.index_info && state.index_info.upload_enabled && state.status !== "running" && state.status !== "initializing");
  }
  window.addEventListener("dragenter", (e) => {
    if (!canAcceptUpload()) return;
    e.preventDefault();
    dragDepth++;
    $("dragOverlay").classList.add("visible");
  });
  window.addEventListener("dragover", (e) => {
    if (!canAcceptUpload()) return;
    e.preventDefault();
  });
  window.addEventListener("dragleave", () => {
    if (!canAcceptUpload()) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) $("dragOverlay").classList.remove("visible");
  });
  window.addEventListener("drop", (e) => {
    if (!canAcceptUpload()) return;
    e.preventDefault();
    dragDepth = 0;
    $("dragOverlay").classList.remove("visible");
    const files = (e.dataTransfer && e.dataTransfer.files) || [];
    if (!files.length) return;
    // Drop routing: DB가 비어 있으면 교재로, 준비되어 있으면 시험지로
    if (!corpusReady(state)) {
      uploadCorpusFiles(files);
      return;
    }
    uploadPdfFile(files[0]);
  });

  if ($("dragOverlay")) {
    // 오버레이 문구를 현재 단계에 맞춰 보여준다
    const setOverlayText = () => {
      const box = $("dragOverlay").querySelector(".drag-overlay-box");
      if (!box) return;
      const h2 = box.querySelector("h2");
      const p = box.querySelector("p");
      if (!h2 || !p || !state) return;
      if (!corpusReady(state)) {
        h2.textContent = "부교재 PDF를 여기에 놓으세요";
        p.textContent = "교재 DB가 구성된 후 시험지 PDF를 올릴 수 있습니다";
      } else {
        h2.textContent = "시험지 PDF를 여기에 놓으세요";
        p.textContent = "드롭하면 즉시 문항 판독과 출처 분석, 총평 리포트 작성을 시작합니다";
      }
    };
    setInterval(setOverlayText, 1500);
  }

  window.addEventListener("ztd-ready", () => {
    if (state) applyState(state);
  });
  window.addEventListener("load", () => {
    if ($("questionList")) renderMath($("questionList"));
    if ($("execPage")) renderMath($("execPage"));
    if ($("studyPage")) renderMath($("studyPage"));
  });

  if (window.__INITIAL_STATE__) {
    applyState(window.__INITIAL_STATE__);
    return;
  }

  setInterval(() => {
    if (state && (state.status === "running" || state.status === "initializing")) {
      state.elapsed_sec = Number(state.elapsed_sec || 0) + 1;
      renderProgress(state);
    }
  }, 1000);

  function connect() {
    try {
      const es = new EventSource("/api/events");
      es.onmessage = (ev) => {
        try { applyState(JSON.parse(ev.data)); } catch (_) {}
      };
      es.onerror = () => {};
    } catch (_) {
      setInterval(async () => {
        try {
          const res = await fetch("/api/state", { cache: "no-store" });
          if (res.ok) applyState(await res.json());
        } catch (_) {}
      }, 1000);
    }
  }

  connect();
})();
</script>
</body>
</html>
"""
