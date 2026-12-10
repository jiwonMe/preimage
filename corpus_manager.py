#!/usr/bin/env python3
"""
Corpus (textbook) DB manager for the exam tracer web app.

Flow
1. 사용자가 부교재 PDF를 Web UI에 드래그 앤 드롭
2. 백그라운드 워커가 교재별로 OCR -> 문항 병합/해설 생성 -> 3계층 IR 추출
   (`<corpus_dir>/<stem>.ir3.jsonl`)
3. 전체 교재 IR을 임베딩 + 다중 교재 IBF 계산 후 로컬 벡터 인덱스 저장
4. 인덱스를 다시 로드해 시험지 매칭에 즉시 사용 가능하도록 교체
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from openai import AsyncOpenAI

import ir3_matcher as matcher
import pdf_to_3layer_ir as ir_pipe
from env_utils import env_bool, env_int, env_str


# =============================================================================
# 1. 설정 및 상태 스키마
# =============================================================================

@dataclass
class CorpusConfig:
    corpus_dir: Path
    index_dir: Path
    upload_dir: Path
    ocr_model: str
    solve_model: str
    ir_model: str
    embed_model: str
    concurrency: int = 4
    dpi: int = 200
    batch_size: int = 64
    max_batch_chars: int = 8000
    max_text_chars: int = 4000
    auto_solve: bool = True
    use_json_object: bool = True
    min_books_for_ibf: int = 3
    ibf_sim_threshold: float = 0.86
    ocr_api_key: Optional[str] = None
    ocr_base_url: Optional[str] = None
    solve_api_key: Optional[str] = None
    solve_base_url: Optional[str] = None
    ir_api_key: Optional[str] = None
    ir_base_url: Optional[str] = None
    embed_api_key: Optional[str] = None
    embed_base_url: Optional[str] = None


@dataclass
class CorpusBook:
    stem: str
    pdf_name: str
    ir3_path: str
    n_items: int = 0
    added_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    status: str = "ready"  # processing | ready | error
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem": self.stem,
            "pdf_name": self.pdf_name,
            "ir3_path": self.ir3_path,
            "n_items": self.n_items,
            "added_at": self.added_at,
            "status": self.status,
            "message": self.message,
        }


# =============================================================================
# 2. CorpusManager
# =============================================================================

class CorpusManager:
    """부교재 PDF 업로드 -> IR 추출 -> 벡터 인덱스 재구성 파이프라인."""

    MANIFEST_NAME = "manifest.json"

    def __init__(
        self,
        config: CorpusConfig,
        *,
        on_state: Callable[..., None],
        on_book: Callable[[dict[str, Any]], None],
        on_index_ready: Callable[[Any, dict[str, Any]], None],
        on_log: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.config = config
        self._on_state = on_state          # (status, phase, message, completed, total, error)
        self._on_book = on_book            # (book_dict)
        self._on_index_ready = on_index_ready  # (store, index_info)
        self._on_log = on_log

        self.config.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.config.corpus_dir / self.MANIFEST_NAME

        self._lock = threading.Lock()
        self._pending: "queue.Queue[Path]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._books: dict[str, CorpusBook] = {}
        self._load_manifest()
        self._seed_from_existing_outputs()

    # ------------------------------------------------------------------
    # Manifest / books
    # ------------------------------------------------------------------

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        for row in data.get("books", []):
            stem = str(row.get("stem") or "")
            if not stem:
                continue
            self._books[stem] = CorpusBook(
                stem=stem,
                pdf_name=str(row.get("pdf_name") or f"{stem}.pdf"),
                ir3_path=str(row.get("ir3_path") or ""),
                n_items=int(row.get("n_items") or 0),
                added_at=str(row.get("added_at") or ""),
                status="ready",
            )

    def _save_manifest(self) -> None:
        payload = {"books": [b.to_dict() for b in self._books.values()]}
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _seed_from_existing_outputs(self) -> None:
        """기존에 CLI로 만든 `*.ir3.jsonl`이 있으면 코퍼스에 자동 편입 (최초 1회)."""
        if self._books:
            return
        candidates: list[Path] = []
        for pattern in ("*.ir3.jsonl", "../*.ir3.jsonl", "../../*.ir3.jsonl"):
            candidates.extend(sorted(self.config.corpus_dir.glob(pattern)))
        # out_dir 상위에서 흔한 위치도 확인
        for extra in (self.config.corpus_dir.parent, self.config.corpus_dir.parent.parent):
            if extra.is_dir():
                candidates.extend(sorted(extra.glob("*.ir3.jsonl")))
        seen: set[str] = set()
        added = False
        for fp in candidates:
            try:
                rp = fp.resolve()
            except OSError:
                continue
            if str(rp) in seen or not rp.is_file():
                continue
            seen.add(str(rp))
            if rp.parent == self.config.corpus_dir.resolve():
                continue
            rows = matcher.load_jsonl(rp)
            if not rows:
                continue
            stem = rp.name[: -len(".ir3.jsonl")]
            self._books[stem] = CorpusBook(
                stem=stem,
                pdf_name=stem + ".pdf",
                ir3_path=str(rp),
                n_items=len(rows),
            )
            added = True
        if added:
            self._save_manifest()

    def books(self) -> list[dict[str, Any]]:
        with self._lock:
            return [b.to_dict() for b in self._books.values()]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total_items = sum(b.n_items for b in self._books.values() if b.status == "ready")
            return {"n_books": len(self._books), "n_items": total_items}

    def is_busy(self) -> bool:
        with self._lock:
            w = self._worker
            return bool(w and w.is_alive())

    # ------------------------------------------------------------------
    # Enqueue & worker
    # ------------------------------------------------------------------

    def enqueue(self, pdf_path: Path) -> None:
        """업로드된 교재 PDF를 대기열에 넣고, 워커가 없으면 시작."""
        with self._lock:
            self._pending.put(pdf_path)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run_worker, name="corpus-indexer", daemon=True)
                self._worker.start()

    def rebuild(self) -> None:
        """이미 등록된 교재 IR만으로 인덱스를 재구성 (인덱스 유실/초기 구축 시)."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._rebuild_worker, name="corpus-reindex", daemon=True)
            self._worker.start()

    def _rebuild_worker(self) -> None:
        try:
            self._rebuild_index()
        finally:
            with self._lock:
                self._worker = None

    def _run_worker(self) -> None:
        try:
            processed_any = False
            while True:
                try:
                    pdf_path = self._pending.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._index_single_book(pdf_path)
                    processed_any = True
                except Exception as exc:
                    self._log(f"교재 처리 실패 ({pdf_path.name}): {exc}", "error")
                    self._on_state("error", "error", f"{pdf_path.name} 처리 실패: {exc}", 0, 0, str(exc))

            if processed_any:
                self._rebuild_index()
            else:
                self._on_state("ready", "done", "교재 DB 준비 완료", 0, 0, None)
        finally:
            with self._lock:
                self._worker = None

    # ------------------------------------------------------------------
    # Single book pipeline
    # ------------------------------------------------------------------

    def _clients(self) -> dict[str, AsyncOpenAI]:
        c = self.config

        def _mk(key: Optional[str], url: Optional[str]) -> AsyncOpenAI:
            assert key
            return AsyncOpenAI(api_key=key, base_url=url)

        out: dict[str, AsyncOpenAI] = {"embed": _mk(c.embed_api_key, c.embed_base_url)}
        if c.ir_api_key:
            out["ir"] = _mk(c.ir_api_key, c.ir_base_url)
        if c.ocr_api_key:
            out["ocr"] = _mk(c.ocr_api_key, c.ocr_base_url)
        if c.auto_solve and c.solve_api_key:
            out["solve"] = _mk(c.solve_api_key, c.solve_base_url)
        return out

    def _index_single_book(self, pdf_path: Path) -> None:
        c = self.config
        stem = pdf_path.stem
        ir3_path = c.corpus_dir / f"{stem}.ir3.jsonl"
        ocr_path = c.corpus_dir / f"{stem}.ocr.jsonl"

        book = CorpusBook(
            stem=stem,
            pdf_name=pdf_path.name,
            ir3_path=str(ir3_path),
            status="processing",
            message="OCR 준비 중",
        )
        with self._lock:
            self._books[stem] = book
        self._on_book(book.to_dict())
        self._log(f"[교재] {pdf_path.name} 인덱싱 시작", "info")

        async def _pipeline() -> int:
            clients = self._clients()
            ocr_client = clients.get("ocr")
            ir_client = clients.get("ir")

            if ocr_client is None or ir_client is None:
                raise RuntimeError("교재 인덱싱에 필요한 OCR/IR API 키가 없습니다.")

            # 1) OCR
            self._on_state("indexing", "ocr", f"{pdf_path.name} 페이지 판독 중...", 0, 0, None)
            book.message = "OCR"
            self._on_book(book.to_dict())
            ocr_pages = await ir_pipe.run_stage1_ocr(
                client=ocr_client,
                pdf_path=pdf_path,
                ocr_jsonl_path=ocr_path,
                model=c.ocr_model,
                dpi=c.dpi,
                concurrency=c.concurrency,
                page_range=None,
                resume=True,
                use_json_object=c.use_json_object,
                monitor=None,
            )

            merged = ir_pipe.merge_ocr_pages_to_items(ocr_pages, pdf_path)
            if not merged:
                raise RuntimeError("교재에서 문항을 추출하지 못했습니다.")

            # 2) 해설 없는 문항 자동 풀이
            if c.auto_solve and "solve" in clients:
                self._on_state("indexing", "solve", f"{pdf_path.name} 해설 생성 중... ({len(merged)}문항)", 0, len(merged), None)
                book.message = "해설 생성"
                self._on_book(book.to_dict())
                await ir_pipe.run_missing_solution_generation(
                    client=clients["solve"],
                    merged_items=merged,
                    solved_jsonl_path=c.corpus_dir / f"{stem}.solved.jsonl",
                    model=c.solve_model,
                    concurrency=c.concurrency,
                    resume=True,
                    use_json_object=c.use_json_object,
                    monitor=None,
                )

            # 3) 3계층 IR
            self._on_state("indexing", "ir3", f"{pdf_path.name} 구조 분석 중... ({len(merged)}문항)", 0, len(merged), None)
            book.message = "구조 분석"
            self._on_book(book.to_dict())
            records = await ir_pipe.run_stage2_ir(
                client=ir_client,
                merged_items=merged,
                ir_jsonl_path=ir3_path,
                model=c.ir_model,
                concurrency=c.concurrency,
                resume=True,
                include_notes=False,
                use_json_object=c.use_json_object,
                monitor=None,
            )
            return len(records)

        n_items = asyncio.run(_pipeline())
        book.n_items = n_items
        book.status = "ready"
        book.message = f"{n_items}문항"
        with self._lock:
            self._books[stem] = book
            self._save_manifest()
        self._on_book(book.to_dict())
        self._log(f"[교재] {pdf_path.name} 완료 ({n_items}문항)", "info")

    # ------------------------------------------------------------------
    # Index rebuild
    # ------------------------------------------------------------------

    def _collect_ir3_paths(self) -> list[Path]:
        paths: dict[str, Path] = {}
        with self._lock:
            for b in self._books.values():
                if b.ir3_path:
                    p = Path(b.ir3_path)
                    if p.is_file():
                        paths[str(p.resolve())] = p
        for fp in sorted(self.config.corpus_dir.glob("*.ir3.jsonl")):
            paths[str(fp.resolve())] = fp
        return list(paths.values())

    def _rebuild_index(self) -> None:
        c = self.config
        ir3_files = self._collect_ir3_paths()
        if not ir3_files:
            self._on_state("error", "store", "인덱싱할 교재가 없습니다.", 0, 0, "empty corpus")
            return

        self._on_state("indexing", "embed", f"교재 {len(ir3_files)}권 임베딩 준비 중...", 0, len(ir3_files), None)
        self._log(f"[DB] 교재 {len(ir3_files)}권 인덱스 재구성 시작", "info")

        records: list[dict[str, Any]] = []
        for fp in ir3_files:
            rows = matcher.load_jsonl(fp)
            records.extend(rows)

        if not records:
            self._on_state("error", "store", "교재 IR 레코드가 비어 있습니다.", 0, 0, "no records")
            return

        clients = self._clients()
        embed_client = clients["embed"]

        async def _build() -> tuple[int, int, list[str]]:
            l1_texts = [matcher.build_layer1_text(r) for r in records]
            l3_texts = [matcher.build_layer3_text(r) for r in records]

            steps_meta: list[dict[str, Any]] = []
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
                    step_texts.append(matcher.build_step_text(st))

            self._on_state(
                "indexing",
                "embed",
                f"임베딩 생성 중... (L1={len(l1_texts)}, L3={len(l3_texts)}, 단계={len(step_texts)})",
                0,
                0,
                None,
            )

            total_batches = (
                matcher.count_batches(l1_texts, c.batch_size, c.max_batch_chars, c.max_text_chars)
                + matcher.count_batches(l3_texts, c.batch_size, c.max_batch_chars, c.max_text_chars)
                + matcher.count_batches(step_texts, c.batch_size, c.max_batch_chars, c.max_text_chars)
            )
            done = {"n": 0}
            lock = threading.Lock()

            def _tick() -> None:
                with lock:
                    done["n"] += 1
                    cur = done["n"]
                self._on_state(
                    "indexing",
                    "embed",
                    f"임베딩 {cur}/{total_batches} 배치 완료",
                    cur,
                    total_batches,
                    None,
                )

            def _retry(msg: str) -> None:
                self._log(msg, "warn")

            l1_vecs, l3_vecs, step_vecs = await asyncio.gather(
                matcher.embed_texts_batch(
                    embed_client, l1_texts, c.embed_model, c.batch_size, c.concurrency,
                    max_batch_chars=c.max_batch_chars, max_text_chars=c.max_text_chars,
                    on_batch_done=_tick, on_retry=_retry,
                ),
                matcher.embed_texts_batch(
                    embed_client, l3_texts, c.embed_model, c.batch_size, c.concurrency,
                    max_batch_chars=c.max_batch_chars, max_text_chars=c.max_text_chars,
                    on_batch_done=_tick, on_retry=_retry,
                ),
                matcher.embed_texts_batch(
                    embed_client, step_texts, c.embed_model, c.batch_size, c.concurrency,
                    max_batch_chars=c.max_batch_chars, max_text_chars=c.max_text_chars,
                    on_batch_done=_tick, on_retry=_retry,
                ),
            )

            self._on_state("indexing", "ibf", "다중 교재 역교재빈도(IBF) 계산 중...", 0, 0, None)
            step_doc_ids = [s["doc_id"] for s in steps_meta]
            df_arr, ibf_arr = await asyncio.to_thread(
                matcher.compute_step_ibf_across_books,
                step_vecs,
                step_doc_ids,
                c.ibf_sim_threshold,
                1024,
                c.min_books_for_ibf,
            )
            for i, st in enumerate(steps_meta):
                st["df_books"] = int(df_arr[i])
                st["step_ibf"] = round(float(ibf_arr[i]), 4)

            token_df_books = matcher.compute_sparse_token_df_books(records)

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
                    "sparse_fingerprints": matcher.extract_sparse_fingerprints(r),
                    "ir": r["ir"],
                }
                for r in records
            ]

            self._on_state("indexing", "store", "벡터 인덱스 저장 중...", 0, 0, None)
            store = matcher.LocalVectorStore(c.index_dir)
            await asyncio.to_thread(
                store.save,
                items_meta,
                steps_meta,
                l1_vecs,
                l3_vecs,
                step_vecs,
                token_df_books,
                c.embed_model,
            )
            store.load()
            books = sorted({it["doc_id"] for it in items_meta})
            if len(books) < c.min_books_for_ibf:
                self._log(
                    f"[DB] 교재가 {len(books)}권(< {c.min_books_for_ibf})이라 보편 유형 필터는 중립값으로 동작합니다. "
                    f"보편 유형 판정을 원하면 교재를 {c.min_books_for_ibf}권 이상 올려 주세요.",
                    "warn",
                )
            return len(items_meta), len(books), books

        try:
            n_items, n_books, books = asyncio.run(_build())
        except Exception as exc:
            self._on_state("error", "store", f"인덱스 생성 실패: {exc}", 0, 0, str(exc))
            self._log(f"[DB] 인덱스 생성 실패: {exc}", "error")
            return

        store = matcher.LocalVectorStore(c.index_dir)
        store.load()
        index_info = {
            "backend": "local",
            "n_books": n_books,
            "n_items": n_items,
            "books": books,
            "index_dir": str(c.index_dir),
        }
        self._on_index_ready(store, index_info)
        msg = f"교재 DB 준비 완료 · {n_books}권 {n_items:,}문항"
        self._on_state("ready", "done", msg, n_items, n_items, None)
        self._log(f"[DB] {msg}", "info")

    # ------------------------------------------------------------------
    # Admin
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """코퍼스/인덱스 초기화 (교재 IR 파일과 인덱스만 삭제)."""
        with self._lock:
            for b in list(self._books.values()):
                p = Path(b.ir3_path)
                if p.is_file() and p.parent == self.config.corpus_dir.resolve():
                    try:
                        p.unlink()
                    except OSError:
                        pass
                for suffix in (".ocr.jsonl", ".solved.jsonl", ".report.json"):
                    sp = self.config.corpus_dir / f"{b.stem}{suffix}"
                    if sp.is_file():
                        try:
                            sp.unlink()
                        except OSError:
                            pass
            self._books.clear()
            self._save_manifest()

        for name in ("index_meta.json", "index_vecs.npz"):
            p = self.config.index_dir / name
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass

        self._on_index_ready(None, {"backend": "local", "n_books": 0, "n_items": 0, "books": []})
        self._on_state("idle", "done", "교재 DB가 초기화되었습니다.", 0, 0, None)
        self._log("[DB] 교재 DB 초기화 완료", "info")

    def _log(self, message: str, level: str = "info") -> None:
        if self._on_log is not None:
            try:
                self._on_log(message, level)
            except Exception:
                pass


def build_corpus_config(
    *,
    corpus_dir: Path,
    index_dir: Path,
    upload_dir: Path,
    ocr_model: str,
    solve_model: str,
    ir_model: str,
    embed_model: str,
    concurrency: int,
    dpi: int,
    auto_solve: bool,
    use_json_object: bool,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> CorpusConfig:
    """`.env`/CLI 값을 반영한 CorpusConfig 생성."""
    return CorpusConfig(
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        upload_dir=upload_dir,
        ocr_model=ocr_model,
        solve_model=solve_model,
        ir_model=ir_model,
        embed_model=embed_model,
        concurrency=concurrency,
        dpi=dpi,
        batch_size=env_int("EMBED_BATCH_SIZE", "BATCH_SIZE", default=64),
        max_batch_chars=env_int("EMBED_MAX_BATCH_CHARS", default=8000),
        max_text_chars=env_int("EMBED_MAX_TEXT_CHARS", default=4000),
        auto_solve=auto_solve,
        use_json_object=use_json_object,
        min_books_for_ibf=env_int("MIN_BOOKS_FOR_IBF", default=3),
        ibf_sim_threshold=0.86,
        ocr_api_key=api_key or env_str("OCR_API_KEY", "OPENAI_API_KEY"),
        ocr_base_url=base_url or env_str("OCR_BASE_URL", "OPENAI_BASE_URL"),
        solve_api_key=api_key or env_str("SOLVE_API_KEY", "IR_API_KEY", "OPENAI_API_KEY"),
        solve_base_url=base_url or env_str("SOLVE_BASE_URL", "IR_BASE_URL", "OPENAI_BASE_URL"),
        ir_api_key=api_key or env_str("IR_API_KEY", "OPENAI_API_KEY"),
        ir_base_url=base_url or env_str("IR_BASE_URL", "OPENAI_BASE_URL"),
        embed_api_key=api_key or env_str("EMBED_API_KEY", "OPENAI_API_KEY"),
        embed_base_url=base_url or env_str("EMBED_BASE_URL", "OPENAI_BASE_URL"),
    )
