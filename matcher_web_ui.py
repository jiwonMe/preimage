#!/usr/bin/env python3
"""
Real-time Web UI monitor for ir3_matcher.py (index & match commands).
Reuses MonitorWebServer from web_ui.py (Python stdlib only).
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from typing import Any, Optional

from web_ui import MonitorWebServer

INDEX_PHASES = (
    ("load", 1, "IR JSONL 로드", "부교재 *.ir3.jsonl 파싱 및 교재 집계"),
    ("embed", 2, "배치 임베딩", "Layer 1 · Layer 3 · 추론 단계 벡터 생성"),
    ("ibf", 3, "IBF 사전 계산", "다중 교재 역교재빈도(IBF) 산출"),
    ("store", 4, "인덱스 저장", "Local(.npz) 또는 pgvector DB 적재"),
)

MATCH_PHASES = (
    ("embed", 1, "기출 임베딩", "입력 시험지 Layer 1·2·3 배치 임베딩"),
    ("pass1", 2, "Pass 1 · 1차 스코어링", "하이브리드 후보 검색 및 고특이도 앵커 식별"),
    ("pass2", 3, "Pass 2 · 베이즈 & 조합", "시험지 사전확률 재정렬 + 잔여 단계 조합 탐색"),
    ("diff", 4, "LLM 변형 Diff", "확정 문항 변형 연산자·표면/논리 차이 분석"),
)


class MatcherMonitor:
    """Thread-safe progress state + SSE broadcaster for ir3_matcher.py."""

    def __init__(self, mode: str, max_logs: int = 300) -> None:
        if mode not in ("index", "match"):
            raise ValueError(f"Unsupported monitor mode: {mode}")
        self.mode = mode
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._version = 0
        self._stop_event = threading.Event()
        self._max_logs = max_logs
        self._log_seq = 0
        self._started_mono = time.monotonic()

        phase_defs = INDEX_PHASES if mode == "index" else MATCH_PHASES
        self._phase_order = [p[0] for p in phase_defs]

        self._state: dict[str, Any] = {
            "mode": mode,
            "status": "initializing",  # initializing | running | completed | failed
            "error": None,
            "started_at": self._now_iso(),
            "finished_at": None,
            "elapsed_sec": 0.0,
            "current_phase": None,
            "config": {},
            "output_path": None,
            "output_saved": False,
            "phases": {
                pid: {
                    "id": pid,
                    "index": idx,
                    "title": title,
                    "subtitle": subtitle,
                    "status": "waiting",  # waiting | running | done | skipped | error
                    "total": 0,
                    "completed": 0,
                    "active": 0,
                    "message": "",
                    "started_at": None,
                    "finished_at": None,
                    "elapsed_sec": 0.0,
                    "_started_mono": None,
                }
                for pid, idx, title, subtitle in phase_defs
            },
            # Index-mode details
            "files": [],      # [{name, count, doc_ids}]
            "embed_streams": {},  # name -> {label, total, completed}
            "corpus_stats": {},
            # Match-mode details
            "bayes_info": {},
            "match_items": {},  # query_item_key -> dict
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
        for pid in self._phase_order:
            p = dict(self._state["phases"][pid])
            start_m = p.pop("_started_mono", None)
            if p["status"] == "running" and start_m is not None:
                p["elapsed_sec"] = round(now_mono - start_m, 2)
            phases_out.append(p)

        match_list = sorted(
            self._state["match_items"].values(),
            key=lambda x: x["order"],
        )

        elapsed = (
            self._state["elapsed_sec"]
            if self._state["status"] in ("completed", "failed")
            else round(now_mono - self._started_mono, 2)
        )

        payload = {
            "version": self._version,
            "mode": self.mode,
            "status": self._state["status"],
            "error": self._state["error"],
            "started_at": self._state["started_at"],
            "finished_at": self._state["finished_at"],
            "elapsed_sec": elapsed,
            "current_phase": self._state["current_phase"],
            "config": self._state["config"],
            "output_path": self._state["output_path"],
            "output_saved": self._state["output_saved"],
            "phases": phases_out,
            "files": self._state["files"],
            "embed_streams": list(self._state["embed_streams"].values()),
            "corpus_stats": self._state["corpus_stats"],
            "bayes_info": self._state["bayes_info"],
            "match_items": match_list,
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
    # Lifecycle & Phase API
    # ------------------------------------------------------------------

    def set_config(self, config: dict[str, Any], output_path: Optional[str] = None) -> None:
        with self._cond:
            self._state["status"] = "running"
            self._state["config"] = config
            self._state["output_path"] = output_path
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

    def start_phase(self, phase: str, total: int = 0, message: str = "") -> None:
        with self._cond:
            p = self._state["phases"][phase]
            p["status"] = "running"
            p["total"] = total
            p["completed"] = 0
            p["active"] = 0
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
        active: Optional[int] = None,
        message: Optional[str] = None,
    ) -> None:
        with self._cond:
            p = self._state["phases"][phase]
            if total is not None:
                p["total"] = total
            if completed is not None:
                p["completed"] = completed
            if active is not None:
                p["active"] = active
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

    def mark_output_saved(self, path: Optional[str] = None) -> None:
        with self._cond:
            if path:
                self._state["output_path"] = path
            self._state["output_saved"] = True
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
    # Index & Embed helpers
    # ------------------------------------------------------------------

    def add_loaded_file(self, name: str, count: int, doc_ids: list[str]) -> None:
        with self._cond:
            self._state["files"].append({"name": name, "count": count, "doc_ids": doc_ids})
            self._bump_locked()

    def set_corpus_stats(self, stats: dict[str, Any]) -> None:
        with self._cond:
            self._state["corpus_stats"].update(stats)
            self._bump_locked()

    def init_embed_streams(self, streams: list[tuple[str, str, int]]) -> None:
        """streams: [(stream_id, label, total_batches), ...]"""
        with self._cond:
            self._state["embed_streams"] = {
                sid: {"id": sid, "label": label, "total": total, "completed": 0}
                for sid, label, total in streams
            }
            total_batches = sum(t for _, _, t in streams)
            p = self._state["phases"]["embed"]
            p["total"] = total_batches
            p["completed"] = 0
            self._bump_locked()

    def advance_embed_stream(self, stream_id: str, inc: int = 1) -> None:
        with self._cond:
            st = self._state["embed_streams"].get(stream_id)
            if st is not None:
                st["completed"] = min(st["total"], st["completed"] + inc)
            p = self._state["phases"]["embed"]
            p["completed"] = sum(x["completed"] for x in self._state["embed_streams"].values())
            p["message"] = " · ".join(
                f"{x['label']} {x['completed']}/{x['total']}"
                for x in self._state["embed_streams"].values()
            )
            self._bump_locked()

    # ------------------------------------------------------------------
    # Match helpers
    # ------------------------------------------------------------------

    def set_bayes_info(self, info: dict[str, Any]) -> None:
        with self._cond:
            self._state["bayes_info"] = info
            self._bump_locked()

    def init_match_items(self, records: list[dict[str, Any]]) -> None:
        with self._cond:
            for idx, r in enumerate(records):
                key = r["item_key"]
                self._state["match_items"][key] = {
                    "order": idx,
                    "query_doc_id": r["doc_id"],
                    "query_item_key": key,
                    "domain": r.get("ir", {}).get("layer1_slots", {}).get("domain"),
                    "status": "pending",  # pending | pass1_done | matched | diff_running | done
                    "verdict": None,
                    "confidence": None,
                    "surface_inheritance": None,
                    "logic_preservation": None,
                    "avg_ibf": None,
                    "cross_book_margin": None,
                    "bayesian_applied": False,
                    "combo_gain": 0.0,
                    "primary_sources": [],
                    "step_alignments": [],
                    "runner_up_other_books": [],
                    "transformation_diff": None,
                    "is_anchor": False,
                }
            self._bump_locked()

    def update_match_item(self, item_key: str, **fields: Any) -> None:
        with self._cond:
            rec = self._state["match_items"].get(item_key)
            if rec is None:
                return
            rec.update(fields)
            self._bump_locked()


def create_matcher_web_server(
    monitor: MatcherMonitor,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> MonitorWebServer:
    return MonitorWebServer(monitor=monitor, host=host, port=port, html=MATCHER_DASHBOARD_HTML)


# =============================================================================
# Matcher Dashboard HTML / CSS / JS
# =============================================================================

MATCHER_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>3-Layer IR Matcher Monitor</title>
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
    --purple: #a78bfa;
    --purple-soft: rgba(167, 139, 250, 0.15);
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
  .header-left { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
  .title-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .title { margin: 0; font-size: 17px; font-weight: 650; letter-spacing: -0.01em; }
  .mode-badge {
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 6px;
    background: var(--purple-soft);
    color: var(--purple);
    border: 1px solid rgba(167, 139, 250, 0.35);
  }
  .meta-chips { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; color: var(--text-muted); }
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

  .header-right { display: flex; align-items: center; gap: 14px; }
  .elapsed-box { text-align: right; }
  .elapsed-label { font-size: 11px; color: var(--text-dim); }
  .elapsed-val { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 18px; font-weight: 650; }

  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid transparent;
  }
  .status-pill .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .status-pill.running { color: var(--accent); background: var(--accent-soft); border-color: rgba(79, 140, 255, 0.35); }
  .status-pill.running .dot { animation: pulse 1.4s ease-in-out infinite; }
  .status-pill.completed { color: var(--success); background: var(--success-soft); border-color: rgba(34, 197, 94, 0.35); }
  .status-pill.failed { color: var(--danger); background: var(--danger-soft); border-color: rgba(239, 68, 68, 0.35); }
  .status-pill.initializing { color: var(--text-muted); background: var(--surface-2); border-color: var(--border); }
  .conn-note { font-size: 11.5px; color: var(--text-dim); text-align: right; }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.8); } }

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

  .phases-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 1024px) { .phases-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 600px) { .phases-grid { grid-template-columns: 1fr; } }

  .phase-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .phase-card.state-running { border-color: rgba(79, 140, 255, 0.55); }
  .phase-card.state-done { border-color: rgba(34, 197, 94, 0.35); }
  .phase-card.state-error { border-color: rgba(239, 68, 68, 0.55); }
  .phase-top { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; }
  .phase-num { font-family: var(--mono); font-size: 11px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.05em; }
  .phase-title { font-size: 14.5px; font-weight: 650; margin-top: 2px; }
  .phase-sub { font-size: 11.5px; color: var(--text-muted); margin-top: 2px; }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
  }
  .badge.waiting, .badge.pending { background: var(--surface-3); color: var(--text-dim); }
  .badge.running, .badge.pass1_done, .badge.diff_running { background: var(--accent-soft); color: var(--accent); }
  .badge.done, .badge.matched, .badge.SINGLE_SOURCE { background: var(--success-soft); color: var(--success); }
  .badge.MULTI_SOURCE_COMBO { background: var(--purple-soft); color: var(--purple); }
  .badge.UNIVERSAL_TYPE { background: var(--warn-soft); color: var(--warn); }
  .badge.ORIGINAL_OR_UNKNOWN, .badge.skipped { background: var(--surface-3); color: var(--text-muted); }
  .badge.error { background: var(--danger-soft); color: var(--danger); }

  .progress-wrap { display: flex; flex-direction: column; gap: 5px; }
  .progress-bar { height: 6px; border-radius: 999px; background: var(--surface-3); overflow: hidden; }
  .progress-fill { height: 100%; border-radius: 999px; background: var(--accent); transition: width 0.25s ease; width: 0%; }
  .phase-card.state-done .progress-fill { background: var(--success); }
  .phase-card.state-error .progress-fill { background: var(--danger); }
  .phase-card.state-skipped .progress-fill { background: var(--text-dim); }
  .phase-metrics { display: flex; justify-content: space-between; font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 12px; color: var(--text-muted); }
  .phase-metrics .main-count { color: var(--text); font-weight: 600; }
  .phase-msg { font-size: 11.5px; color: var(--text-dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-height: 17px; }

  .main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.9fr) minmax(320px, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1080px) { .main-grid { grid-template-columns: 1fr; } }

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
    gap: 10px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-2);
    flex-wrap: wrap;
  }
  .panel-body { padding: 14px 16px; display: flex; flex-direction: column; gap: 14px; }

  .summary-row { display: flex; flex-wrap: wrap; gap: 8px; }
  .stat-pill {
    padding: 6px 11px;
    border-radius: 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-size: 12px;
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .stat-pill .num { font-family: var(--mono); font-weight: 700; font-size: 13.5px; }

  .table-wrap { max-height: 500px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  thead th {
    position: sticky; top: 0; background: var(--surface-2); color: var(--text-muted);
    font-weight: 600; text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap;
  }
  tbody td { padding: 8px 10px; border-bottom: 1px solid rgba(37, 48, 70, 0.55); vertical-align: top; }
  tbody tr:last-child td { border-bottom: none; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.clickable:hover { background: var(--surface-2); }
  tbody tr.row-selected { background: var(--accent-soft); }

  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .muted { color: var(--text-muted); }

  .detail-box {
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    background: var(--surface-2);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .detail-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .detail-head h4 { margin: 0; font-size: 13.5px; }
  .block-label { font-size: 11px; font-weight: 650; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; }
  .step-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 12px;
    margin-bottom: 6px;
  }
  .tag-list { display: flex; flex-wrap: wrap; gap: 5px; }
  .tag { font-family: var(--mono); font-size: 11px; padding: 2px 7px; border-radius: 5px; background: var(--surface); border: 1px solid var(--border); color: var(--text-muted); }

  .stream-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
  @media (max-width: 720px) { .stream-grid { grid-template-columns: 1fr; } }
  .stream-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .side-stack { display: flex; flex-direction: column; gap: 14px; }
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
  .output-path { font-family: var(--mono); font-size: 11.5px; color: var(--text-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }

  .log-box {
    max-height: 460px;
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
  .log-line { display: flex; gap: 8px; align-items: baseline; word-break: break-word; }
  .log-time { color: var(--text-dim); flex: none; }
  .log-phase { color: var(--accent); flex: none; min-width: 62px; }
  .log-msg { color: var(--text); }
  .log-line.lvl-warn .log-msg { color: #fcd34d; }
  .log-line.lvl-error .log-msg { color: #fca5a5; }
  .empty { text-align: center; padding: 24px 14px; color: var(--text-dim); font-size: 12.5px; }
  .small-btn { border: 1px solid var(--border-strong); background: var(--surface-3); color: var(--text-muted); border-radius: 6px; padding: 4px 9px; font-size: 11.5px; cursor: pointer; }
  .small-btn.on { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
</style>
</head>
<body>
<div class="app">
  <header class="header">
    <div class="header-left">
      <div class="title-row">
        <h1 class="title">3-Layer IR Matcher Monitor</h1>
        <span id="modeBadge" class="mode-badge">-</span>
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
  <section id="phasesGrid" class="phases-grid"></section>

  <section class="main-grid">
    <div class="panel">
      <div class="panel-header">
        <strong id="mainPanelTitle" style="font-size:13.5px;">상세 진행 현황</strong>
        <span id="mainPanelSub" class="muted mono" style="font-size:11.5px;"></span>
      </div>
      <div id="mainPanelBody" class="panel-body"></div>
    </div>

    <div class="side-stack">
      <div class="panel">
        <div class="panel-header"><strong style="font-size:13px;">출력 / 인덱스 대상</strong></div>
        <div class="panel-body" style="padding:12px 14px;">
          <div id="outputBox"></div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header">
          <strong style="font-size:13px;">실시간 로그</strong>
          <button id="autoScrollBtn" class="small-btn on" type="button">자동 스크롤: ON</button>
        </div>
        <div id="logBox" class="log-box"><div class="empty">로그 대기 중...</div></div>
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
    pass1_done: "1차 완료",
    matched: "매칭 완료",
    diff_running: "Diff 생성 중",
    done: "완료",
    skipped: "생략",
    error: "오류",
  };

  let state = null;
  let selectedKey = null;
  let autoScroll = true;
  let lastLogSeq = 0;

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function fmtDuration(sec) {
    if (sec === null || sec === undefined) return "-";
    const s = Math.max(0, Number(sec));
    if (s < 60) return s.toFixed(1) + "s";
    const m = Math.floor(s / 60);
    return `${String(m).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  }

  function fmtClock(sec) {
    const total = Math.max(0, Math.floor(Number(sec || 0)));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    return h > 0
      ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`
      : `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function renderHeader(s) {
    $("modeBadge").textContent = s.mode === "index" ? "INDEX" : "MATCH";
    const cfg = s.config || {};
    const chips = [];
    if (cfg.backend) chips.push(`<span class="chip">Backend <strong>${esc(cfg.backend)}</strong></span>`);
    if (cfg.embed_model) chips.push(`<span class="chip">Embed <strong>${esc(cfg.embed_model)}</strong></span>`);
    if (cfg.diff_model && cfg.with_diff) chips.push(`<span class="chip">Diff <strong>${esc(cfg.diff_model)}</strong></span>`);
    if (cfg.query_file) chips.push(`<span class="chip">Query <strong>${esc(cfg.query_file)}</strong></span>`);
    if (cfg.n_books !== undefined) chips.push(`<span class="chip">Books <strong>${esc(cfg.n_books)}</strong></span>`);
    if (cfg.concurrency) chips.push(`<span class="chip">Concurrency <strong>${esc(cfg.concurrency)}</strong></span>`);
    $("configChips").innerHTML = chips.join("");

    $("elapsedVal").textContent = fmtClock(s.elapsed_sec);
    $("statusPill").className = `status-pill ${s.status || "initializing"}`;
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
    const html = (s.phases || []).map((p) => {
      const pct = p.total > 0 ? Math.min(100, Math.round((p.completed / p.total) * 100)) : (p.status === "done" ? 100 : 0);
      const countText = p.total > 0
        ? `<span class="main-count">${p.completed}</span> / ${p.total} (${pct}%)`
        : (p.status === "skipped" ? "생략됨" : "-");
      return `
        <div class="phase-card state-${esc(p.status)}">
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
              <span>${p.elapsed_sec > 0 ? fmtDuration(p.elapsed_sec) : ""}</span>
            </div>
          </div>
          <div class="phase-msg" title="${esc(p.message)}">${esc(p.message || "")}</div>
        </div>
      `;
    }).join("");
    $("phasesGrid").innerHTML = html;
  }

  function renderEmbedStreams(streams) {
    if (!streams || !streams.length) return "";
    return `
      <div class="stream-grid">
        ${streams.map((st) => {
          const pct = st.total > 0 ? Math.round((st.completed / st.total) * 100) : 100;
          return `
            <div class="stream-card">
              <div style="display:flex;justify-content:space-between;font-size:12px;">
                <strong>${esc(st.label)}</strong>
                <span class="mono muted">${st.completed}/${st.total} batches</span>
              </div>
              <div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>
            </div>
          `;
        }).join("")}
      </div>
    `;
  }

  function renderMain(s) {
    const body = $("mainPanelBody");
    if (s.mode === "index") {
      $("mainPanelTitle").textContent = "인덱싱 코퍼스 및 임베딩 배치 현황";
      const stats = s.corpus_stats || {};
      $("mainPanelSub").textContent = stats.total_items ? `총 ${stats.total_items}문항 · 교재 ${stats.n_books || 0}종 · 단계 ${stats.total_steps || 0}개` : "";

      const pills = [];
      if (stats.total_items !== undefined) pills.push(`<div class="stat-pill">총 문항 <span class="num">${stats.total_items}</span></div>`);
      if (stats.n_books !== undefined) pills.push(`<div class="stat-pill">교재 수 <span class="num">${stats.n_books}</span></div>`);
      if (stats.total_steps !== undefined) pills.push(`<div class="stat-pill">추론 단계 <span class="num">${stats.total_steps}</span></div>`);
      if (stats.unique_tokens !== undefined) pills.push(`<div class="stat-pill">Sparse 지문 <span class="num">${stats.unique_tokens}</span></div>`);

      const fileRows = (s.files || []).map((f, i) => `
        <tr>
          <td class="mono muted">${i + 1}</td>
          <td class="mono"><strong>${esc(f.name)}</strong></td>
          <td class="mono">${f.count}</td>
          <td class="muted">${esc((f.doc_ids || []).join(", "))}</td>
        </tr>
      `).join("");

      body.innerHTML = `
        ${pills.length ? `<div class="summary-row">${pills.join("")}</div>` : ""}
        ${renderEmbedStreams(s.embed_streams)}
        ${fileRows ? `
          <div class="table-wrap">
            <table>
              <thead><tr><th>#</th><th>입력 파일</th><th>문항 수</th><th>doc_id</th></tr></thead>
              <tbody>${fileRows}</tbody>
            </table>
          </div>
        ` : `<div class="empty">입력 파일 로드 대기 중...</div>`}
      `;
      return;
    }

    // Match mode
    $("mainPanelTitle").textContent = "문항별 출처 매칭 결과";
    const items = s.match_items || [];
    const counts = { SINGLE_SOURCE: 0, MULTI_SOURCE_COMBO: 0, UNIVERSAL_TYPE: 0, ORIGINAL_OR_UNKNOWN: 0 };
    items.forEach((it) => { if (it.verdict && counts[it.verdict] !== undefined) counts[it.verdict]++; });
    $("mainPanelSub").textContent = items.length ? `총 ${items.length}문항 (행 클릭 시 단계 매칭·Diff 상세)` : "";

    const bayes = s.bayes_info || {};
    const bayesText = bayes.total_anchors
      ? `<div class="stat-pill">앵커 <span class="num">${bayes.total_anchors}</span> · <span class="mono muted">${esc(JSON.stringify(bayes.anchor_books || {}))}</span></div>`
      : "";

    const rows = items.map((it) => {
      const srcs = (it.primary_sources || []).map((x) => `${x.doc_id}:${x.item_key}`).join(" + ") || "-";
      const isSel = selectedKey === it.query_item_key;
      const canClick = Boolean(it.verdict);
      return `
        <tr class="${canClick ? "clickable" : ""} ${isSel ? "row-selected" : ""}" data-key="${esc(it.query_item_key)}">
          <td class="mono"><strong>${esc(it.query_item_key)}</strong>${it.is_anchor ? ` <span class="badge done" style="font-size:10px;">앵커</span>` : ""}</td>
          <td>${it.verdict ? `<span class="badge ${esc(it.verdict)}">${esc(it.verdict)}</span>` : `<span class="badge ${esc(it.status)}">${esc(STATUS_LABEL[it.status] || it.status)}</span>`}</td>
          <td class="mono">${it.confidence !== null ? Number(it.confidence).toFixed(3) : "-"}</td>
          <td class="mono">${it.surface_inheritance !== null ? Number(it.surface_inheritance).toFixed(3) : "-"}</td>
          <td class="mono">${it.logic_preservation !== null ? Number(it.logic_preservation).toFixed(3) : "-"}</td>
          <td class="mono">${it.avg_ibf !== null ? Number(it.avg_ibf).toFixed(2) : "-"}</td>
          <td class="mono">${it.cross_book_margin !== null ? Number(it.cross_book_margin).toFixed(3) : "-"}</td>
          <td class="mono">${esc(srcs)}</td>
        </tr>
      `;
    }).join("");

    let detailHtml = "";
    const sel = items.find((x) => x.query_item_key === selectedKey && x.verdict);
    if (sel) {
      const alignHtml = (sel.step_alignments || []).map((a) => `
        <div class="step-card">
          <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <span><strong class="mono">${esc(a.query_step_id)}</strong> (${esc(a.weight_hint)}) ${esc(a.query_lemma)}</span>
            <span class="mono" style="color:var(--accent);">sim ${Number(a.similarity).toFixed(3)} · IBF ${Number(a.step_ibf).toFixed(2)}</span>
          </div>
          <div class="muted mono" style="font-size:11.5px;margin-top:3px;">
            → ${esc(a.matched_doc_id || "-")}:${esc(a.matched_item_key || "-")} [${esc(a.matched_step_id || "-")}] ${esc(a.matched_lemma || "")}
          </div>
        </div>
      `).join("");

      const diff = sel.transformation_diff;
      const diffHtml = diff ? `
        <div>
          <div class="block-label">LLM Transformation Diff</div>
          <div class="tag-list" style="margin-bottom:6px;">
            ${(diff.operators || []).map((op) => `<span class="tag">${esc(op)}</span>`).join("")}
          </div>
          <div class="step-card">
            <div><strong>표면 변화:</strong> <span class="muted">${esc(diff.surface_changes)}</span></div>
            <div style="margin-top:4px;"><strong>논리 변화:</strong> <span class="muted">${esc(diff.logic_changes)}</span></div>
            <div style="margin-top:4px;"><strong>요약:</strong> ${esc(diff.summary)}</div>
          </div>
        </div>
      ` : "";

      detailHtml = `
        <div class="detail-box">
          <div class="detail-head">
            <h4>${esc(sel.query_item_key)} · ${esc(sel.verdict)} (종합 ${Number(sel.confidence).toFixed(3)}, 조합 상승 +${Number(sel.combo_gain || 0).toFixed(3)})</h4>
            <button id="closeDetailBtn" class="small-btn" type="button">닫기</button>
          </div>
          ${diffHtml}
          <div>
            <div class="block-label">Layer 2 · 추론 단계 정렬 (${(sel.step_alignments || []).length}단계)</div>
            ${alignHtml || `<div class="muted">단계 정렬 정보 없음</div>`}
          </div>
        </div>
      `;
    }

    body.innerHTML = `
      <div class="summary-row">
        <div class="stat-pill"><span class="badge SINGLE_SOURCE">SINGLE</span><span class="num">${counts.SINGLE_SOURCE}</span></div>
        <div class="stat-pill"><span class="badge MULTI_SOURCE_COMBO">COMBO</span><span class="num">${counts.MULTI_SOURCE_COMBO}</span></div>
        <div class="stat-pill"><span class="badge UNIVERSAL_TYPE">UNIVERSAL</span><span class="num">${counts.UNIVERSAL_TYPE}</span></div>
        <div class="stat-pill"><span class="badge ORIGINAL_OR_UNKNOWN">UNKNOWN</span><span class="num">${counts.ORIGINAL_OR_UNKNOWN}</span></div>
        ${bayesText}
      </div>
      ${renderEmbedStreams(s.embed_streams)}
      ${rows ? `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>기출 문항</th>
                <th>판정</th>
                <th>종합</th>
                <th>표면</th>
                <th>논리</th>
                <th>IBF</th>
                <th>마진</th>
                <th>매칭 출처</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      ` : `<div class="empty">매칭 대기 중...</div>`}
      ${detailHtml}
    `;

    body.querySelectorAll("tr[data-key]").forEach((tr) => {
      if (!tr.classList.contains("clickable")) return;
      tr.addEventListener("click", () => {
        const k = tr.getAttribute("data-key");
        selectedKey = selectedKey === k ? null : k;
        renderMain(state);
      });
    });
    const closeBtn = $("closeDetailBtn");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        selectedKey = null;
        renderMain(state);
      });
    }
  }

  function renderOutput(s) {
    $("outputBox").innerHTML = `
      <div class="output-row">
        <div class="output-path" title="${esc(s.output_path || "")}">${esc(s.output_path || "-")}</div>
        <span class="badge ${s.output_saved ? "done" : "waiting"}">${s.output_saved ? "저장됨" : "대기"}</span>
      </div>
    `;
  }

  function renderLogs(s) {
    const logs = s.logs || [];
    const box = $("logBox");
    if (!logs.length) {
      box.innerHTML = `<div class="empty">로그 대기 중...</div>`;
      return;
    }
    const latest = logs[logs.length - 1].seq;
    if (latest === lastLogSeq) return;
    lastLogSeq = latest;
    box.innerHTML = logs.map((l) => `
      <div class="log-line lvl-${esc(l.level)}">
        <span class="log-time">${esc(l.time)}</span>
        <span class="log-phase">[${esc(String(l.phase || "").toUpperCase())}]</span>
        <span class="log-msg">${esc(l.message)}</span>
      </div>
    `).join("");
    if (autoScroll) box.scrollTop = box.scrollHeight;
  }

  function applyState(next) {
    state = next;
    renderHeader(state);
    renderPhases(state);
    renderMain(state);
    renderOutput(state);
    renderLogs(state);
  }

  $("autoScrollBtn").addEventListener("click", () => {
    autoScroll = !autoScroll;
    const btn = $("autoScrollBtn");
    btn.textContent = `자동 스크롤: ${autoScroll ? "ON" : "OFF"}`;
    btn.classList.toggle("on", autoScroll);
  });

  setInterval(() => {
    if (state && state.status === "running") {
      state.elapsed_sec = Number(state.elapsed_sec || 0) + 1;
      $("elapsedVal").textContent = fmtClock(state.elapsed_sec);
    }
  }, 1000);

  function connect() {
    try {
      const es = new EventSource("/api/events");
      es.onopen = () => { $("connNote").textContent = "실시간 연결됨 (SSE)"; };
      es.onmessage = (ev) => { try { applyState(JSON.parse(ev.data)); } catch (_) {} };
      es.onerror = () => {
        if (state && (state.status === "completed" || state.status === "failed")) {
          $("connNote").textContent = "실행 종료 (최종 상태 표시 중)";
          es.close();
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
