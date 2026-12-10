#!/usr/bin/env python3
"""
Lightweight stdlib-only Web UI monitor for pdf_to_3layer_ir.py.
Tracks every pipeline phase (PDF Render -> Stage 1 OCR -> Merge -> Stage 2 3-Layer IR)
and streams live updates over Server-Sent Events (SSE) with JSON polling fallback.
"""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional


PHASE_ORDER = ("render", "stage1_ocr", "merge", "solve", "stage2_ir")

PHASE_META = {
    "render": {
        "index": 1,
        "title": "PDF 렌더링",
        "subtitle": "PDF 페이지를 PNG 이미지로 변환",
    },
    "stage1_ocr": {
        "index": 2,
        "title": "병렬 Vision OCR",
        "subtitle": "페이지별 수식·문항·해설 추출 (.ocr.jsonl)",
    },
    "merge": {
        "index": 3,
        "title": "멀티페이지 병합",
        "subtitle": "이어지는 해설·문항 조각을 독립 문항으로 병합",
    },
    "solve": {
        "index": 4,
        "title": "해설 자동 생성",
        "subtitle": "해설 없는 문항의 표준 풀이 생성 (.solved.jsonl)",
    },
    "stage2_ir": {
        "index": 5,
        "title": "3계층 IR 추출",
        "subtitle": "Layer 1·2·3 구조화 및 스키마 검증 (.ir3.jsonl)",
    },
}


class PipelineMonitor:
    """Thread-safe pipeline progress state + SSE broadcaster."""

    def __init__(self, max_logs: int = 300) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._version = 0
        self._stop_event = threading.Event()
        self._max_logs = max_logs
        self._log_seq = 0
        self._started_mono = time.monotonic()

        self._state: dict[str, Any] = {
            "status": "initializing",  # initializing | running | completed | failed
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
            },
            "phases": {
                key: {
                    "id": key,
                    "index": PHASE_META[key]["index"],
                    "title": PHASE_META[key]["title"],
                    "subtitle": PHASE_META[key]["subtitle"],
                    "status": "waiting",  # waiting | running | done | skipped | error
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
                for key in PHASE_ORDER
            },
            "ocr_pages": {},   # str(page_num) -> dict
            "merged_items": [],  # list of lightweight summaries
            "solve_items": {},  # item_key -> dict
            "ir_items": {},    # item_key -> dict
            "logs": [],
        }
        self._cached_snapshot_json = self._serialize_locked()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _now_hms() -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _serialize_locked(self) -> str:
        now_mono = time.monotonic()
        phases_out = []
        for key in PHASE_ORDER:
            p = dict(self._state["phases"][key])
            start_m = p.pop("_started_mono", None)
            if p["status"] == "running" and start_m is not None:
                p["elapsed_sec"] = round(now_mono - start_m, 2)
            phases_out.append(p)

        ocr_list = sorted(
            self._state["ocr_pages"].values(),
            key=lambda x: x["page_num"],
        )
        solve_list = sorted(
            self._state["solve_items"].values(),
            key=lambda x: x["order"],
        )
        ir_list = sorted(
            self._state["ir_items"].values(),
            key=lambda x: x["order"],
        )

        elapsed = (
            self._state["elapsed_sec"]
            if self._state["status"] in ("completed", "failed")
            else round(now_mono - self._started_mono, 2)
        )

        payload = {
            "version": self._version,
            "status": self._state["status"],
            "error": self._state["error"],
            "started_at": self._state["started_at"],
            "finished_at": self._state["finished_at"],
            "elapsed_sec": elapsed,
            "current_phase": self._state["current_phase"],
            "config": self._state["config"],
            "outputs": self._state["outputs"],
            "phases": phases_out,
            "ocr_pages": ocr_list,
            "merged_items": self._state["merged_items"],
            "solve_items": solve_list,
            "ir_items": ir_list,
            "logs": self._state["logs"],
        }
        return json.dumps(payload, ensure_ascii=False)

    def _bump_locked(self) -> None:
        self._version += 1
        self._cached_snapshot_json = self._serialize_locked()
        self._cond.notify_all()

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
    # Pipeline lifecycle updates
    # ------------------------------------------------------------------

    def set_config(
        self,
        config: dict[str, Any],
        ocr_jsonl: str,
        ir_jsonl: str,
        solved_jsonl: Optional[str] = None,
    ) -> None:
        with self._cond:
            self._state["status"] = "running"
            self._state["config"] = config
            self._state["outputs"]["ocr_jsonl"] = ocr_jsonl
            self._state["outputs"]["solved_jsonl"] = solved_jsonl
            self._state["outputs"]["ir_jsonl"] = ir_jsonl
            self._bump_locked()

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

    def mark_output_saved(self, kind: str) -> None:
        with self._cond:
            if kind == "ocr":
                self._state["outputs"]["ocr_saved"] = True
            elif kind == "solved":
                self._state["outputs"]["solved_saved"] = True
            elif kind == "ir":
                self._state["outputs"]["ir_saved"] = True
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

    # ------------------------------------------------------------------
    # Stage 1 OCR per-page tracking
    # ------------------------------------------------------------------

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
                        "retries": 0,
                        "duration_sec": 0.0,
                        "error": None,
                    }
                else:
                    self._state["ocr_pages"][str(p)] = {
                        "page_num": p,
                        "status": "pending",
                        "page_type": None,
                        "items_count": 0,
                        "item_keys": [],
                        "retries": 0,
                        "duration_sec": None,
                        "error": None,
                    }
            self._recompute_ocr_counts_locked()
            self._bump_locked()

    def update_ocr_page(
        self,
        page_num: int,
        status: str,
        *,
        page_type: Optional[str] = None,
        items_count: Optional[int] = None,
        item_keys: Optional[list[str]] = None,
        retries: Optional[int] = None,
        duration_sec: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._cond:
            rec = self._state["ocr_pages"].setdefault(
                str(page_num),
                {
                    "page_num": page_num,
                    "status": status,
                    "page_type": None,
                    "items_count": 0,
                    "item_keys": [],
                    "retries": 0,
                    "duration_sec": None,
                    "error": None,
                },
            )
            rec["status"] = status
            if page_type is not None:
                rec["page_type"] = page_type
            if items_count is not None:
                rec["items_count"] = items_count
            if item_keys is not None:
                rec["item_keys"] = item_keys
            if retries is not None:
                rec["retries"] = retries
            if duration_sec is not None:
                rec["duration_sec"] = round(duration_sec, 2)
            rec["error"] = error
            self._recompute_ocr_counts_locked()
            self._bump_locked()

    def _recompute_ocr_counts_locked(self) -> None:
        pages = self._state["ocr_pages"].values()
        p = self._state["phases"]["stage1_ocr"]
        p["total"] = len(pages)
        p["cached"] = sum(1 for x in pages if x["status"] == "cached")
        p["completed"] = sum(1 for x in pages if x["status"] in ("done", "cached"))
        p["active"] = sum(1 for x in pages if x["status"] in ("running", "retrying"))
        p["failed"] = sum(1 for x in pages if x["status"] == "error")

    # ------------------------------------------------------------------
    # Merge phase tracking
    # ------------------------------------------------------------------

    def set_merged_items(self, items: list[dict[str, Any]]) -> None:
        with self._cond:
            self._state["merged_items"] = items
            p = self._state["phases"]["merge"]
            p["total"] = len(items)
            p["completed"] = len(items)
            self._bump_locked()

    # ------------------------------------------------------------------
    # Solve phase (missing solution generation) tracking
    # ------------------------------------------------------------------

    def init_solve_items(self, ordered_items: list[dict[str, Any]], cached_items: dict[str, dict[str, Any]]) -> None:
        with self._cond:
            self._state["solve_items"].clear()
            for idx, item in enumerate(ordered_items):
                key = item["item_key"]
                if key in cached_items:
                    info = cached_items[key]
                    self._state["solve_items"][key] = {
                        "order": idx,
                        "item_key": key,
                        "section": item.get("section"),
                        "pages": item.get("pages", []),
                        "status": "cached",
                        "answer": info.get("answer"),
                        "solution_len": len(info.get("solution_text") or ""),
                        "solution_preview": (info.get("solution_text") or "")[:1200],
                        "retries": 0,
                        "duration_sec": 0.0,
                        "error": None,
                    }
                else:
                    self._state["solve_items"][key] = {
                        "order": idx,
                        "item_key": key,
                        "section": item.get("section"),
                        "pages": item.get("pages", []),
                        "status": "pending",
                        "answer": item.get("answer"),
                        "solution_len": 0,
                        "solution_preview": "",
                        "retries": 0,
                        "duration_sec": None,
                        "error": None,
                    }
            self._recompute_solve_counts_locked()
            self._bump_locked()

    def update_solve_item(
        self,
        item_key: str,
        status: str,
        *,
        answer: Optional[str] = None,
        solution_text: Optional[str] = None,
        retries: Optional[int] = None,
        duration_sec: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._cond:
            rec = self._state["solve_items"].setdefault(
                item_key,
                {
                    "order": len(self._state["solve_items"]),
                    "item_key": item_key,
                    "section": None,
                    "pages": [],
                    "status": status,
                    "answer": None,
                    "solution_len": 0,
                    "solution_preview": "",
                    "retries": 0,
                    "duration_sec": None,
                    "error": None,
                },
            )
            rec["status"] = status
            if answer is not None:
                rec["answer"] = answer
            if solution_text is not None:
                rec["solution_len"] = len(solution_text)
                rec["solution_preview"] = solution_text[:1200]
            if retries is not None:
                rec["retries"] = retries
            if duration_sec is not None:
                rec["duration_sec"] = round(duration_sec, 2)
            rec["error"] = error
            self._recompute_solve_counts_locked()
            self._bump_locked()

    def _recompute_solve_counts_locked(self) -> None:
        items = self._state["solve_items"].values()
        p = self._state["phases"]["solve"]
        p["total"] = len(items)
        p["cached"] = sum(1 for x in items if x["status"] == "cached")
        p["completed"] = sum(1 for x in items if x["status"] in ("done", "cached"))
        p["active"] = sum(1 for x in items if x["status"] in ("running", "retrying"))
        p["failed"] = sum(1 for x in items if x["status"] == "error")

    # ------------------------------------------------------------------
    # Stage 2 IR per-item tracking
    # ------------------------------------------------------------------

    def init_ir_items(self, ordered_items: list[dict[str, Any]], cached_items: dict[str, dict[str, Any]]) -> None:
        with self._cond:
            for idx, item in enumerate(ordered_items):
                key = item["item_key"]
                if key in cached_items:
                    info = cached_items[key]
                    self._state["ir_items"][key] = {
                        "order": idx,
                        "item_key": key,
                        "section": item.get("section"),
                        "pages": item.get("pages", []),
                        "status": "cached",
                        "domain": info.get("domain"),
                        "question_format": info.get("question_format"),
                        "steps_count": info.get("steps_count", 0),
                        "core_steps": info.get("core_steps", 0),
                        "summary": info.get("summary"),
                        "key_idea": info.get("key_idea"),
                        "steps": info.get("steps", []),
                        "fingerprints": info.get("fingerprints", {}),
                        "retries": 0,
                        "duration_sec": 0.0,
                        "error": None,
                    }
                else:
                    self._state["ir_items"][key] = {
                        "order": idx,
                        "item_key": key,
                        "section": item.get("section"),
                        "pages": item.get("pages", []),
                        "status": "pending",
                        "domain": None,
                        "question_format": None,
                        "steps_count": 0,
                        "core_steps": 0,
                        "summary": None,
                        "key_idea": None,
                        "steps": [],
                        "fingerprints": {},
                        "retries": 0,
                        "duration_sec": None,
                        "error": None,
                    }
            self._recompute_ir_counts_locked()
            self._bump_locked()

    def update_ir_item(
        self,
        item_key: str,
        status: str,
        *,
        domain: Optional[str] = None,
        question_format: Optional[str] = None,
        steps_count: Optional[int] = None,
        core_steps: Optional[int] = None,
        summary: Optional[str] = None,
        key_idea: Optional[str] = None,
        steps: Optional[list[dict[str, Any]]] = None,
        fingerprints: Optional[dict[str, Any]] = None,
        retries: Optional[int] = None,
        duration_sec: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._cond:
            rec = self._state["ir_items"].setdefault(
                item_key,
                {
                    "order": len(self._state["ir_items"]),
                    "item_key": item_key,
                    "section": None,
                    "pages": [],
                    "status": status,
                    "domain": None,
                    "question_format": None,
                    "steps_count": 0,
                    "core_steps": 0,
                    "summary": None,
                    "key_idea": None,
                    "steps": [],
                    "fingerprints": {},
                    "retries": 0,
                    "duration_sec": None,
                    "error": None,
                },
            )
            rec["status"] = status
            if domain is not None:
                rec["domain"] = domain
            if question_format is not None:
                rec["question_format"] = question_format
            if steps_count is not None:
                rec["steps_count"] = steps_count
            if core_steps is not None:
                rec["core_steps"] = core_steps
            if summary is not None:
                rec["summary"] = summary
            if key_idea is not None:
                rec["key_idea"] = key_idea
            if steps is not None:
                rec["steps"] = steps
            if fingerprints is not None:
                rec["fingerprints"] = fingerprints
            if retries is not None:
                rec["retries"] = retries
            if duration_sec is not None:
                rec["duration_sec"] = round(duration_sec, 2)
            rec["error"] = error
            self._recompute_ir_counts_locked()
            self._bump_locked()

    def _recompute_ir_counts_locked(self) -> None:
        items = self._state["ir_items"].values()
        p = self._state["phases"]["stage2_ir"]
        p["total"] = len(items)
        p["cached"] = sum(1 for x in items if x["status"] == "cached")
        p["completed"] = sum(1 for x in items if x["status"] in ("done", "cached"))
        p["active"] = sum(1 for x in items if x["status"] in ("running", "retrying"))
        p["failed"] = sum(1 for x in items if x["status"] == "error")


# =============================================================================
# Embedded Web Server (ThreadingHTTPServer + SSE)
# =============================================================================

class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MonitorWebServer:
    def __init__(
        self,
        monitor: Any,
        host: str = "127.0.0.1",
        port: int = 8765,
        html: Optional[str] = None,
    ) -> None:
        self.monitor = monitor
        self.host = host
        self.requested_port = port
        self.port = port
        self.html = html if html is not None else DASHBOARD_HTML
        self._server: Optional[_QuietThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, open_browser: bool = False) -> str:
        monitor = self.monitor
        dashboard_html = self.html

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return  # Silence per-request stdout noise

            def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send_bytes(dashboard_html.encode("utf-8"), "text/html; charset=utf-8")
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

                self._send_bytes(b'{"error":"not found"}', "application/json", status=HTTPStatus.NOT_FOUND)

        server = self._bind_server(Handler)
        self._server = server
        self.port = int(server.server_address[1])
        self._thread = threading.Thread(target=server.serve_forever, name="pipeline-web-ui", daemon=True)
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
        # Try requested port first, then up to +20, finally ephemeral port 0
        ports_to_try = list(range(self.requested_port, self.requested_port + 20)) + [0]
        last_exc: Optional[Exception] = None
        for candidate in ports_to_try:
            try:
                return _QuietThreadingHTTPServer((self.host, candidate), handler_cls)
            except OSError as exc:
                last_exc = exc
                continue
        raise RuntimeError(f"웹 UI 서버 포트를 바인딩할 수 없습니다: {last_exc}")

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


# =============================================================================
# Dashboard HTML / CSS / JS
# =============================================================================

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>3-Layer IR Pipeline Monitor</title>
<style>
  :root {
    --bg: #0b0e14;
    --surface: #121722;
    --surface-2: #171e2c;
    --surface-3: #1e2738;
    --border: #253046;
    --border-strong: #334361;
    --text: #e6edf7;
    --text-muted: #93a3bd;
    --text-dim: #697994;
    --accent: #4f8cff;
    --accent-soft: rgba(79, 140, 255, 0.14);
    --success: #22c55e;
    --success-soft: rgba(34, 197, 94, 0.14);
    --warn: #f59e0b;
    --warn-soft: rgba(245, 158, 11, 0.15);
    --danger: #ef4444;
    --danger-soft: rgba(239, 68, 68, 0.15);
    --cached: #a78bfa;
    --cached-soft: rgba(167, 139, 250, 0.15);
    --radius: 10px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  .app {
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 24px 36px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  /* Header */
  .header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 16px 20px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  .header-left {
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  .title-row {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .title {
    margin: 0;
    font-size: 17px;
    font-weight: 650;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .pdf-name {
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--text-muted);
    background: var(--surface-2);
    border: 1px solid var(--border);
    padding: 2px 8px;
    border-radius: 6px;
    max-width: 460px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .meta-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 12px;
    color: var(--text-muted);
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 11.5px;
  }
  .chip strong { color: var(--text); font-weight: 500; }

  .header-right {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .elapsed-box {
    text-align: right;
  }
  .elapsed-label {
    font-size: 11px;
    color: var(--text-dim);
  }
  .elapsed-val {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 18px;
    font-weight: 650;
    color: var(--text);
  }

  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid transparent;
  }
  .status-pill .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
  }
  .status-pill.running {
    color: var(--accent);
    background: var(--accent-soft);
    border-color: rgba(79, 140, 255, 0.35);
  }
  .status-pill.running .dot {
    animation: pulse 1.4s ease-in-out infinite;
  }
  .status-pill.completed {
    color: var(--success);
    background: var(--success-soft);
    border-color: rgba(34, 197, 94, 0.35);
  }
  .status-pill.failed {
    color: var(--danger);
    background: var(--danger-soft);
    border-color: rgba(239, 68, 68, 0.35);
  }
  .status-pill.initializing {
    color: var(--text-muted);
    background: var(--surface-2);
    border-color: var(--border);
  }
  .conn-note {
    font-size: 11.5px;
    color: var(--text-dim);
    text-align: right;
  }

  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
  }

  /* Error Banner */
  .error-banner {
    display: none;
    padding: 12px 16px;
    border-radius: var(--radius);
    background: var(--danger-soft);
    border: 1px solid rgba(239, 68, 68, 0.45);
    color: #fecaca;
    font-family: var(--mono);
    font-size: 12.5px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .error-banner.visible { display: block; }

  /* Phase Stepper Cards */
  .phases-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 1240px) {
    .phases-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  }
  @media (max-width: 780px) {
    .phases-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 520px) {
    .phases-grid { grid-template-columns: 1fr; }
  }

  .phase-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
    position: relative;
  }
  .phase-card:hover { border-color: var(--border-strong); background: var(--surface-2); }
  .phase-card.selected { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
  .phase-card.state-running { border-color: rgba(79, 140, 255, 0.55); }
  .phase-card.state-done { border-color: rgba(34, 197, 94, 0.35); }
  .phase-card.state-error { border-color: rgba(239, 68, 68, 0.55); }

  .phase-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
  }
  .phase-num {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .phase-title {
    font-size: 14.5px;
    font-weight: 650;
    margin-top: 2px;
  }
  .phase-sub {
    font-size: 11.5px;
    color: var(--text-muted);
    margin-top: 2px;
  }

  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
  }
  .badge.waiting { background: var(--surface-3); color: var(--text-dim); }
  .badge.pending { background: var(--surface-3); color: var(--text-dim); }
  .badge.running { background: var(--accent-soft); color: var(--accent); }
  .badge.retrying { background: var(--warn-soft); color: var(--warn); }
  .badge.done { background: var(--success-soft); color: var(--success); }
  .badge.cached { background: var(--cached-soft); color: var(--cached); }
  .badge.skipped { background: var(--surface-3); color: var(--text-muted); }
  .badge.error { background: var(--danger-soft); color: var(--danger); }

  .progress-wrap {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .progress-bar {
    height: 6px;
    border-radius: 999px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--accent);
    transition: width 0.25s ease;
    width: 0%;
  }
  .phase-card.state-done .progress-fill { background: var(--success); }
  .phase-card.state-error .progress-fill { background: var(--danger); }
  .phase-card.state-skipped .progress-fill { background: var(--text-dim); }

  .phase-metrics {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    color: var(--text-muted);
  }
  .phase-metrics .main-count { color: var(--text); font-weight: 600; }
  .phase-msg {
    font-size: 11.5px;
    color: var(--text-dim);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-height: 17px;
  }

  /* Main Split */
  .main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.85fr) minmax(320px, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1080px) {
    .main-grid { grid-template-columns: 1fr; }
  }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-2);
    flex-wrap: wrap;
  }
  .tabs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .tab-btn {
    border: 1px solid transparent;
    background: transparent;
    color: var(--text-muted);
    padding: 6px 11px;
    border-radius: 7px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .tab-btn:hover { background: var(--surface-3); color: var(--text); }
  .tab-btn.active {
    background: var(--accent-soft);
    border-color: rgba(79, 140, 255, 0.35);
    color: var(--accent);
  }
  .tab-count {
    font-family: var(--mono);
    font-size: 11px;
    padding: 0 5px;
    border-radius: 5px;
    background: rgba(255,255,255,0.06);
  }

  .panel-body {
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  /* Page Tile Grid for OCR */
  .tile-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11.5px;
    color: var(--text-muted);
  }
  .legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .legend-dot { width: 10px; height: 10px; border-radius: 3px; }
  .c-pending { background: var(--surface-3); border: 1px solid var(--border-strong); }
  .c-running { background: var(--accent); }
  .c-retrying { background: var(--warn); }
  .c-done { background: var(--success); }
  .c-cached { background: var(--cached); }
  .c-error { background: var(--danger); }

  .page-tiles {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .page-tile {
    width: 34px;
    height: 28px;
    border-radius: 5px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    color: var(--text-muted);
    background: var(--surface-3);
    border: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
  }
  .page-tile.st-running { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  .page-tile.st-retrying { background: var(--warn-soft); border-color: var(--warn); color: var(--warn); }
  .page-tile.st-done { background: var(--success-soft); border-color: rgba(34, 197, 94, 0.5); color: #86efac; }
  .page-tile.st-cached { background: var(--cached-soft); border-color: rgba(167, 139, 250, 0.5); color: #ddd6fe; }
  .page-tile.st-error { background: var(--danger-soft); border-color: var(--danger); color: #fca5a5; }

  /* Tables */
  .table-wrap {
    max-height: 460px;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  thead th {
    position: sticky;
    top: 0;
    background: var(--surface-2);
    color: var(--text-muted);
    font-weight: 600;
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
    z-index: 1;
  }
  tbody td {
    padding: 8px 10px;
    border-bottom: 1px solid rgba(37, 48, 70, 0.55);
    vertical-align: top;
  }
  tbody tr:last-child td { border-bottom: none; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.clickable:hover { background: var(--surface-2); }
  tbody tr.row-selected { background: var(--accent-soft); }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .muted { color: var(--text-muted); }
  .err-text { color: #fca5a5; font-family: var(--mono); font-size: 11.5px; max-width: 280px; word-break: break-word; }

  /* IR Detail Drawer */
  .ir-detail {
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    background: var(--surface-2);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .ir-detail-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .ir-detail h4 { margin: 0; font-size: 13.5px; }
  .ir-block-label {
    font-size: 11px;
    font-weight: 650;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
  }
  .ir-summary {
    font-size: 12.5px;
    color: var(--text);
    background: var(--surface);
    padding: 8px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
  }
  .step-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .step-item {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 12px;
  }
  .step-top {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
    margin-bottom: 3px;
  }
  .weight-core { background: var(--warn-soft); color: var(--warn); }
  .weight-supporting { background: var(--accent-soft); color: var(--accent); }
  .weight-routine { background: var(--surface-3); color: var(--text-muted); }
  .tag-list {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .tag {
    font-family: var(--mono);
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 5px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text-muted);
  }

  /* Right column: Outputs + Logs */
  .side-stack {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .output-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .output-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 7px;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .output-path {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--text-muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
  }

  .log-box {
    max-height: 440px;
    overflow: auto;
    font-family: var(--mono);
    font-size: 11.5px;
    line-height: 1.55;
    padding: 10px 12px;
    background: #090c11;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .log-line {
    display: flex;
    gap: 8px;
    align-items: baseline;
    word-break: break-word;
  }
  .log-time { color: var(--text-dim); flex: none; }
  .log-phase {
    color: var(--accent);
    flex: none;
    min-width: 68px;
  }
  .log-msg { color: var(--text); }
  .log-line.lvl-warn .log-msg { color: #fcd34d; }
  .log-line.lvl-error .log-msg { color: #fca5a5; }

  .empty {
    text-align: center;
    padding: 28px 16px;
    color: var(--text-dim);
    font-size: 12.5px;
  }

  .small-btn {
    border: 1px solid var(--border-strong);
    background: var(--surface-3);
    color: var(--text-muted);
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 11.5px;
    cursor: pointer;
  }
  .small-btn:hover { color: var(--text); }
  .small-btn.on { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
</style>
</head>
<body>
<div class="app">
  <!-- Header -->
  <header class="header">
    <div class="header-left">
      <div class="title-row">
        <h1 class="title">3-Layer IR Pipeline Monitor</h1>
        <span id="pdfName" class="pdf-name">대기 중...</span>
      </div>
      <div id="configChips" class="meta-chips"></div>
    </div>
    <div class="header-right">
      <div class="elapsed-box">
        <div class="elapsed-label">총 경과 시간</div>
        <div id="elapsedVal" class="elapsed-val">00:00</div>
      </div>
      <div>
        <div id="statusPill" class="status-pill initializing">
          <span class="dot"></span>
          <span id="statusText">초기화 중</span>
        </div>
        <div id="connNote" class="conn-note">SSE 연결 중...</div>
      </div>
    </div>
  </header>

  <div id="errorBanner" class="error-banner"></div>

  <!-- 4-Phase Stepper -->
  <section id="phasesGrid" class="phases-grid"></section>

  <!-- Main Content -->
  <section class="main-grid">
    <!-- Left: Phase Inspector -->
    <div class="panel">
      <div class="panel-header">
        <div class="tabs">
          <button class="tab-btn active" data-tab="stage1_ocr">
            Phase 2 · OCR 페이지 <span id="cntOcr" class="tab-count">0</span>
          </button>
          <button class="tab-btn" data-tab="merge">
            Phase 3 · 병합 문항 <span id="cntMerge" class="tab-count">0</span>
          </button>
          <button class="tab-btn" data-tab="solve">
            Phase 4 · 해설 생성 <span id="cntSolve" class="tab-count">0</span>
          </button>
          <button class="tab-btn" data-tab="stage2_ir">
            Phase 5 · 3계층 IR <span id="cntIr" class="tab-count">0</span>
          </button>
        </div>
        <div id="tabSubInfo" class="muted mono" style="font-size:11.5px;"></div>
      </div>
      <div id="inspectorBody" class="panel-body"></div>
    </div>

    <!-- Right: Outputs + Logs -->
    <div class="side-stack">
      <div class="panel">
        <div class="panel-header">
          <strong style="font-size:13px;">출력 파일</strong>
        </div>
        <div class="panel-body" style="padding:12px 14px;">
          <div id="outputList" class="output-list"></div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <strong style="font-size:13px;">실시간 로그</strong>
          <button id="autoScrollBtn" class="small-btn on" type="button">자동 스크롤: ON</button>
        </div>
        <div id="logBox" class="log-box">
          <div class="empty">로그 대기 중...</div>
        </div>
      </div>
    </div>
  </section>
</div>

<script>
(() => {
  const STATUS_LABEL = {
    initializing: "초기화 중",
    running: "실행 중",
    completed: "완료됨",
    failed: "실패",
    waiting: "대기",
    pending: "대기",
    retrying: "재시도 중",
    done: "완료",
    cached: "캐시",
    skipped: "생략",
    error: "오류",
  };

  const PHASE_SHORT = {
    system: "SYSTEM",
    render: "RENDER",
    stage1_ocr: "OCR",
    merge: "MERGE",
    solve: "SOLVE",
    stage2_ir: "IR3",
  };

  let state = null;
  let activeTab = "stage1_ocr";
  let userSelectedTab = false;
  let selectedSolveKey = null;
  let selectedIrKey = null;
  let autoScroll = true;
  let lastLogSeq = 0;

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtDuration(sec) {
    if (sec === null || sec === undefined) return "-";
    const s = Math.max(0, Number(sec));
    if (s < 60) return s.toFixed(1) + "s";
    const m = Math.floor(s / 60);
    const rem = Math.floor(s % 60);
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function fmtClock(sec) {
    const total = Math.max(0, Math.floor(Number(sec || 0)));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function renderHeader(s) {
    const cfg = s.config || {};
    $("pdfName").textContent = cfg.pdf_name || "준비 중...";
    $("pdfName").title = cfg.pdf_path || "";

    const chips = [];
    if (cfg.ocr_model) chips.push(`<span class="chip">OCR <strong>${esc(cfg.ocr_model)}</strong></span>`);
    if (cfg.solve_model && cfg.auto_solve) chips.push(`<span class="chip">Solve <strong>${esc(cfg.solve_model)}</strong></span>`);
    if (cfg.ir_model) chips.push(`<span class="chip">IR <strong>${esc(cfg.ir_model)}</strong></span>`);
    if (cfg.dpi) chips.push(`<span class="chip">DPI <strong>${esc(cfg.dpi)}</strong></span>`);
    if (cfg.concurrency) chips.push(`<span class="chip">Concurrency <strong>${esc(cfg.concurrency)}</strong></span>`);
    if (cfg.pages) chips.push(`<span class="chip">Pages <strong>${esc(cfg.pages)}</strong></span>`);
    if (cfg.resume) chips.push(`<span class="chip"><strong>RESUME</strong></span>`);
    if (cfg.skip_ocr) chips.push(`<span class="chip"><strong>SKIP OCR</strong></span>`);
    $("configChips").innerHTML = chips.join("");

    $("elapsedVal").textContent = fmtClock(s.elapsed_sec);

    const pill = $("statusPill");
    pill.className = `status-pill ${s.status || "initializing"}`;
    $("statusText").textContent = STATUS_LABEL[s.status] || s.status;

    const errBanner = $("errorBanner");
    if (s.error) {
      errBanner.textContent = "오류: " + s.error;
      errBanner.classList.add("visible");
    } else {
      errBanner.classList.remove("visible");
    }
  }

  function renderPhases(s) {
    const phases = s.phases || [];
    const html = phases.map((p) => {
      const pct = p.total > 0 ? Math.min(100, Math.round((p.completed / p.total) * 100)) : (p.status === "done" ? 100 : 0);
      const isSelected =
        (activeTab === p.id) ||
        (p.id === "render" && activeTab === "stage1_ocr" && s.current_phase === "render");
      const countText = p.total > 0
        ? `<span class="main-count">${p.completed}</span> / ${p.total} (${pct}%)`
        : (p.status === "skipped" ? "생략됨" : "-");
      const extras = [];
      if (p.active > 0) extras.push(`진행 ${p.active}`);
      if (p.cached > 0) extras.push(`캐시 ${p.cached}`);
      if (p.failed > 0) extras.push(`실패 ${p.failed}`);
      const rightMeta = extras.length ? extras.join(" · ") : (p.elapsed_sec > 0 ? fmtDuration(p.elapsed_sec) : "");

      return `
        <div class="phase-card state-${esc(p.status)} ${isSelected ? "selected" : ""}" data-phase="${esc(p.id)}">
          <div class="phase-top">
            <div>
              <div class="phase-num">Phase ${p.index}</div>
              <div class="phase-title">${esc(p.title)}</div>
              <div class="phase-sub">${esc(p.subtitle)}</div>
            </div>
            <span class="badge ${esc(p.status)}">${esc(STATUS_LABEL[p.status] || p.status)}</span>
          </div>
          <div class="progress-wrap">
            <div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>
            <div class="phase-metrics">
              <span>${countText}</span>
              <span>${esc(rightMeta)}</span>
            </div>
          </div>
          <div class="phase-msg" title="${esc(p.message)}">${esc(p.message || (p.elapsed_sec > 0 && extras.length ? "소요 " + fmtDuration(p.elapsed_sec) : ""))}</div>
        </div>
      `;
    }).join("");

    const grid = $("phasesGrid");
    grid.innerHTML = html;
    grid.querySelectorAll(".phase-card").forEach((el) => {
      el.addEventListener("click", () => {
        const phaseId = el.getAttribute("data-phase");
        if (phaseId === "render") {
          activeTab = "stage1_ocr";
        } else {
          activeTab = phaseId;
        }
        userSelectedTab = true;
        updateTabs();
        renderInspector(state);
      });
    });
  }

  function updateTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === activeTab);
    });
  }

  function renderInspector(s) {
    if (!s) return;
    const ocrPages = s.ocr_pages || [];
    const merged = s.merged_items || [];
    const solveItems = s.solve_items || [];
    const irItems = s.ir_items || [];

    $("cntOcr").textContent = ocrPages.length;
    $("cntMerge").textContent = merged.length;
    $("cntSolve").textContent = solveItems.length;
    $("cntIr").textContent = irItems.length;

    const body = $("inspectorBody");

    if (activeTab === "stage1_ocr") {
      const doneCnt = ocrPages.filter((p) => p.status === "done" || p.status === "cached").length;
      const activeCnt = ocrPages.filter((p) => p.status === "running" || p.status === "retrying").length;
      $("tabSubInfo").textContent = ocrPages.length ? `완료 ${doneCnt}/${ocrPages.length} · 활성 ${activeCnt}` : "";

      if (!ocrPages.length) {
        body.innerHTML = `<div class="empty">아직 OCR 페이지 작업이 시작되지 않았습니다.</div>`;
        return;
      }

      const tiles = ocrPages.map((p) => `
        <div class="page-tile st-${esc(p.status)}" title="p.${p.page_num} · ${esc(STATUS_LABEL[p.status] || p.status)}${p.page_type ? " · " + esc(p.page_type) : ""}">
          ${p.page_num}
        </div>
      `).join("");

      const rows = ocrPages.map((p) => `
        <tr>
          <td class="mono">p.${p.page_num}</td>
          <td><span class="badge ${esc(p.status)}">${esc(STATUS_LABEL[p.status] || p.status)}</span></td>
          <td class="mono">${esc(p.page_type || "-")}</td>
          <td class="mono">${p.items_count || 0}${p.item_keys && p.item_keys.length ? ` <span class="muted">(${esc(p.item_keys.join(", "))})</span>` : ""}</td>
          <td class="mono">${p.retries || 0}</td>
          <td class="mono">${fmtDuration(p.duration_sec)}</td>
          <td class="err-text">${esc(p.error || "")}</td>
        </tr>
      `).join("");

      body.innerHTML = `
        <div class="tile-legend">
          <span class="legend-item"><span class="legend-dot c-pending"></span>대기</span>
          <span class="legend-item"><span class="legend-dot c-running"></span>처리 중</span>
          <span class="legend-item"><span class="legend-dot c-retrying"></span>재시도</span>
          <span class="legend-item"><span class="legend-dot c-done"></span>완료</span>
          <span class="legend-item"><span class="legend-dot c-cached"></span>캐시</span>
          <span class="legend-item"><span class="legend-dot c-error"></span>오류</span>
        </div>
        <div class="page-tiles">${tiles}</div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>페이지</th>
                <th>상태</th>
                <th>유형</th>
                <th>추출 문항</th>
                <th>재시도</th>
                <th>소요</th>
                <th>비고 / 오류</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
      return;
    }

    if (activeTab === "merge") {
      $("tabSubInfo").textContent = merged.length ? `독립 문항 ${merged.length}개` : "";
      if (!merged.length) {
        body.innerHTML = `<div class="empty">아직 병합 결과가 없습니다.</div>`;
        return;
      }
      const rows = merged.map((m, idx) => `
        <tr>
          <td class="mono muted">${idx + 1}</td>
          <td class="mono"><strong>${esc(m.item_key)}</strong></td>
          <td>${esc(m.section || "-")}</td>
          <td class="mono">p.${esc((m.pages || []).join(","))}</td>
          <td class="mono">${esc(m.answer || "-")}</td>
          <td class="mono">${m.has_solution ? "있음" : "없음"}</td>
          <td class="mono">${m.has_figure ? "있음" : "-"}</td>
          <td class="muted">${esc(m.preview || "")}</td>
        </tr>
      `).join("");

      body.innerHTML = `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>문항 ID</th>
                <th>영역</th>
                <th>페이지</th>
                <th>정답</th>
                <th>해설</th>
                <th>도형</th>
                <th>문항 미리보기</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
      return;
    }

    if (activeTab === "solve") {
      const doneCnt = solveItems.filter((x) => x.status === "done" || x.status === "cached").length;
      const activeCnt = solveItems.filter((x) => x.status === "running" || x.status === "retrying").length;
      $("tabSubInfo").textContent = solveItems.length
        ? `완료 ${doneCnt}/${solveItems.length} · 활성 ${activeCnt} (항목 클릭 시 생성 해설 미리보기)`
        : "해설 생성 대상 없음";

      if (!solveItems.length) {
        body.innerHTML = `<div class="empty">해설이 비어 있는 문항이 없거나 아직 해설 생성 단계가 시작되지 않았습니다.</div>`;
        return;
      }

      const rows = solveItems.map((it) => {
        const isSel = selectedSolveKey === it.item_key;
        const canInspect = (it.status === "done" || it.status === "cached") && Boolean(it.solution_preview);
        return `
          <tr class="${canInspect ? "clickable" : ""} ${isSel ? "row-selected" : ""}" data-solve-key="${esc(it.item_key)}">
            <td class="mono"><strong>${esc(it.item_key)}</strong></td>
            <td class="mono muted">p.${esc((it.pages || []).join(","))}</td>
            <td><span class="badge ${esc(it.status)}">${esc(STATUS_LABEL[it.status] || it.status)}</span></td>
            <td class="mono">${esc(it.answer || "-")}</td>
            <td class="mono">${it.solution_len ? `${it.solution_len}자` : "-"}</td>
            <td class="mono">${it.retries || 0}</td>
            <td class="mono">${fmtDuration(it.duration_sec)}</td>
            <td class="err-text">${esc(it.error || "")}</td>
          </tr>
        `;
      }).join("");

      let detailHtml = "";
      const selected = solveItems.find((x) => x.item_key === selectedSolveKey && x.solution_preview);
      if (selected) {
        detailHtml = `
          <div class="ir-detail">
            <div class="ir-detail-head">
              <h4>${esc(selected.item_key)} · 생성된 표준 해설 (정답: ${esc(selected.answer || "-")})</h4>
              <button id="closeSolveDetail" class="small-btn" type="button">닫기</button>
            </div>
            <div class="ir-summary" style="white-space:pre-wrap;font-family:var(--mono);font-size:12px;">${esc(selected.solution_preview)}${selected.solution_len > 1200 ? "\n..." : ""}</div>
          </div>
        `;
      }

      body.innerHTML = `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>문항 ID</th>
                <th>페이지</th>
                <th>상태</th>
                <th>도출 정답</th>
                <th>해설 길이</th>
                <th>재시도</th>
                <th>소요</th>
                <th>오류</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        ${detailHtml}
      `;

      body.querySelectorAll("tr[data-solve-key]").forEach((tr) => {
        if (!tr.classList.contains("clickable")) return;
        tr.addEventListener("click", () => {
          const k = tr.getAttribute("data-solve-key");
          selectedSolveKey = selectedSolveKey === k ? null : k;
          renderInspector(state);
        });
      });
      const closeBtn = $("closeSolveDetail");
      if (closeBtn) {
        closeBtn.addEventListener("click", () => {
          selectedSolveKey = null;
          renderInspector(state);
        });
      }
      return;
    }

    if (activeTab === "stage2_ir") {
      const doneCnt = irItems.filter((x) => x.status === "done" || x.status === "cached").length;
      const activeCnt = irItems.filter((x) => x.status === "running" || x.status === "retrying").length;
      $("tabSubInfo").textContent = irItems.length ? `완료 ${doneCnt}/${irItems.length} · 활성 ${activeCnt} (항목 클릭 시 IR 미리보기)` : "";

      if (!irItems.length) {
        body.innerHTML = `<div class="empty">아직 3계층 IR 추출 작업이 시작되지 않았습니다.</div>`;
        return;
      }

      const rows = irItems.map((it) => {
        const isSel = selectedIrKey === it.item_key;
        const canInspect = it.status === "done" || it.status === "cached";
        return `
          <tr class="${canInspect ? "clickable" : ""} ${isSel ? "row-selected" : ""}" data-ir-key="${esc(it.item_key)}">
            <td class="mono"><strong>${esc(it.item_key)}</strong></td>
            <td class="mono muted">p.${esc((it.pages || []).join(","))}</td>
            <td><span class="badge ${esc(it.status)}">${esc(STATUS_LABEL[it.status] || it.status)}</span></td>
            <td>${esc(it.domain || "-")}</td>
            <td class="mono">${it.steps_count ? `${it.steps_count} (core ${it.core_steps || 0})` : "-"}</td>
            <td class="mono">${it.retries || 0}</td>
            <td class="mono">${fmtDuration(it.duration_sec)}</td>
            <td class="err-text">${esc(it.error || "")}</td>
          </tr>
        `;
      }).join("");

      let detailHtml = "";
      const selected = irItems.find((x) => x.item_key === selectedIrKey && (x.status === "done" || x.status === "cached"));
      if (selected) {
        const stepsHtml = (selected.steps || []).map((st) => `
          <div class="step-item">
            <div class="step-top">
              <span class="mono"><strong>${esc(st.step_id)}</strong></span>
              <span class="badge weight-${esc(st.weight_hint || "routine")}">${esc(st.weight_hint || "")}</span>
              <strong>${esc(st.lemma_title || "")}</strong>
              ${st.depends_on && st.depends_on.length ? `<span class="mono muted">← ${esc(st.depends_on.join(", "))}</span>` : ""}
            </div>
            <div class="muted">${esc(st.action || "")}</div>
            ${st.canonical_math ? `<div class="mono" style="margin-top:3px;color:var(--accent);">${esc(st.canonical_math)}</div>` : ""}
          </div>
        `).join("");

        const fp = selected.fingerprints || {};
        const fpTags = [
          ...(fp.symbolic_canonical_forms || []),
          ...(fp.mathematical_invariants || []),
          ...(fp.geometric_topology || []),
          ...(fp.concept_tags || []),
        ];

        detailHtml = `
          <div class="ir-detail">
            <div class="ir-detail-head">
              <h4>${esc(selected.item_key)} · ${esc(selected.domain || "")} (${esc(selected.question_format || "")})</h4>
              <button id="closeIrDetail" class="small-btn" type="button">닫기</button>
            </div>
            ${selected.summary ? `
              <div>
                <div class="ir-block-label">Layer 1 · Canonical Problem Summary</div>
                <div class="ir-summary">${esc(selected.summary)}</div>
              </div>
            ` : ""}
            ${selected.key_idea ? `
              <div>
                <div class="ir-block-label">Layer 2 · Key Idea & Reasoning DAG</div>
                <div class="ir-summary" style="margin-bottom:6px;">${esc(selected.key_idea)}</div>
                <div class="step-list">${stepsHtml}</div>
              </div>
            ` : ""}
            ${fpTags.length ? `
              <div>
                <div class="ir-block-label">Layer 3 · Fingerprints & Tags</div>
                <div class="tag-list">${fpTags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>
              </div>
            ` : ""}
          </div>
        `;
      }

      body.innerHTML = `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>문항 ID</th>
                <th>페이지</th>
                <th>상태</th>
                <th>단원 (Domain)</th>
                <th>추론 단계</th>
                <th>재시도</th>
                <th>소요</th>
                <th>오류</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        ${detailHtml}
      `;

      body.querySelectorAll("tr[data-ir-key]").forEach((tr) => {
        if (!tr.classList.contains("clickable")) return;
        tr.addEventListener("click", () => {
          const k = tr.getAttribute("data-ir-key");
          selectedIrKey = selectedIrKey === k ? null : k;
          renderInspector(state);
        });
      });
      const closeBtn = $("closeIrDetail");
      if (closeBtn) {
        closeBtn.addEventListener("click", () => {
          selectedIrKey = null;
          renderInspector(state);
        });
      }
    }
  }

  function renderOutputs(s) {
    const out = s.outputs || {};
    const rows = [
      { label: "Stage 1 OCR", path: out.ocr_jsonl, saved: out.ocr_saved },
      { label: "Generated Solutions", path: out.solved_jsonl, saved: out.solved_saved },
      { label: "Stage 2 IR3", path: out.ir_jsonl, saved: out.ir_saved },
    ].filter((r) => Boolean(r.path));
    $("outputList").innerHTML = rows.map((r) => `
      <div class="output-row">
        <div style="min-width:0;">
          <div style="font-size:11px;color:var(--text-dim);">${esc(r.label)}</div>
          <div class="output-path" title="${esc(r.path || "")}">${esc(r.path || "-")}</div>
        </div>
        <span class="badge ${r.saved ? "done" : "waiting"}">${r.saved ? "저장됨" : "대기"}</span>
      </div>
    `).join("");
  }

  function renderLogs(s) {
    const logs = s.logs || [];
    const box = $("logBox");
    if (!logs.length) {
      box.innerHTML = `<div class="empty">로그 대기 중...</div>`;
      return;
    }
    const latestSeq = logs[logs.length - 1].seq;
    if (latestSeq === lastLogSeq) return;
    lastLogSeq = latestSeq;

    box.innerHTML = logs.map((l) => `
      <div class="log-line lvl-${esc(l.level)}">
        <span class="log-time">${esc(l.time)}</span>
        <span class="log-phase">[${esc(PHASE_SHORT[l.phase] || l.phase)}]</span>
        <span class="log-msg">${esc(l.message)}</span>
      </div>
    `).join("");

    if (autoScroll) {
      box.scrollTop = box.scrollHeight;
    }
  }

  function applyState(next) {
    state = next;
    if (!userSelectedTab && next.current_phase) {
      if (
        next.current_phase === "stage1_ocr" ||
        next.current_phase === "merge" ||
        next.current_phase === "solve" ||
        next.current_phase === "stage2_ir"
      ) {
        activeTab = next.current_phase;
      }
    }
    updateTabs();
    renderHeader(state);
    renderPhases(state);
    renderInspector(state);
    renderOutputs(state);
    renderLogs(state);
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTab = btn.getAttribute("data-tab");
      userSelectedTab = true;
      updateTabs();
      renderInspector(state);
    });
  });

  $("autoScrollBtn").addEventListener("click", () => {
    autoScroll = !autoScroll;
    const btn = $("autoScrollBtn");
    btn.textContent = `자동 스크롤: ${autoScroll ? "ON" : "OFF"}`;
    btn.classList.toggle("on", autoScroll);
  });

  // Live elapsed ticker while running
  setInterval(() => {
    if (state && state.status === "running") {
      state.elapsed_sec = Number(state.elapsed_sec || 0) + 1;
      $("elapsedVal").textContent = fmtClock(state.elapsed_sec);
    }
  }, 1000);

  // Connect SSE with fallback to /api/state
  function connect() {
    let es = null;
    try {
      es = new EventSource("/api/events");
      es.onopen = () => {
        $("connNote").textContent = "실시간 연결됨 (SSE)";
      };
      es.onmessage = (ev) => {
        try {
          applyState(JSON.parse(ev.data));
        } catch (_) {}
      };
      es.onerror = () => {
        if (state && (state.status === "completed" || state.status === "failed")) {
          $("connNote").textContent = "실행 종료 (최종 상태 표시 중)";
          if (es) es.close();
          return;
        }
        $("connNote").textContent = "재연결 대기 중...";
      };
    } catch (_) {
      $("connNote").textContent = "폴링 모드";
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
