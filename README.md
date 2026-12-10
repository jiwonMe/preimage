# Preimage — 시험지 출처 추적 & 변형 문제 스튜디오

> **한국 고등학교 수학 내신/모의고사 시험지 PDF를 올리면, 부교재 어느 문항에서 변형되었는지 문항별로 추적하고, 총평 리포트와 예상 변형 문제까지 만들어 주는 로컬 웹 앱입니다.**
>
> Upload an exam PDF, and Preimage traces each question back to the exact source problem in your textbooks — then generates an executive review, an "exam design DNA" profile, and predicted variant problems to practice with.

- 문항별 **출처 대조**(단일 출처 / 조합 변형 / 보편 유형 / 자체 출제) + 표면 계승도·논리 보존도
- 시험지 전체 **총평 리포트**(출제 경향, 부교재 의존도, 변형 패턴, 대비 전략) + `ztd-charts` 시각화
- 총평에서 뽑은 **출제 설계 DNA**로 **예상 변형 문제 생성 및 채점·해설 학습**
- 모든 화면 **KaTeX 수식 렌더링**, 오프라인 HTML 리포트 저장, MIT 라이선스

---

## 1. 무엇이 필요한가요?

| 항목 | 요구 사항 |
|---|---|
| OS | macOS / Linux / Windows(WSL 권장) |
| Python | **3.9 이상** |
| API | **OpenAI 호환 API 키 1개** (OpenAI, Gemini, OpenRouter, vLLM, LiteLLM 등) |
| 선택 | PostgreSQL + pgvector (교재가 아주 많아 DB로 운영할 때만) |

> ⚠️ 실행하려면 Vision(이미지 입력)과 임베딩을 **둘 다** 지원하는 모델이 필요합니다.
> 기본값은 `gpt-4o`(OCR/IR/Diff) + `text-embedding-3-small`(임베딩)입니다.
> 비용은 교재·시험지 분량에 비례합니다(아래 [비용과 주의사항](#9-비용과-주의사항) 참고).

---

## 2. 설치

```bash
git clone https://github.com/jiwonMe/preimage.git
cd preimage

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install pymupdf openai pydantic numpy
```

pgvector 백엔드까지 쓸 경우에만 추가로:

```bash
pip install "psycopg[binary]" pgvector
```

---

## 3. API 키 설정 (`.env`)

```bash
cp .env.example .env
```

`.env`를 열어 최소한 이 두 줄만 채우면 됩니다.

```ini
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=            # OpenAI 그대로면 비워두기
```

OpenAI 호환 서버(Gemini / OpenRouter / vLLM 등)를 쓸 때 예시:

```ini
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OCR_MODEL=gemini-2.5-flash
SOLVE_MODEL=gemini-2.5-flash
IR_MODEL=gemini-2.5-pro
REPORT_MODEL=gemini-2.5-pro
STUDY_MODEL=gemini-2.5-pro
EMBED_MODEL=text-embedding-004
```

- `.env`의 값은 **CLI 옵션 > 셸 환경변수 > `.env` > 코드 기본값** 순서로 적용됩니다.
- `.env`는 `.gitignore`에 포함되어 커밋되지 않습니다.

---

## 4. 실행

```bash
make run
# = python3 trace_exam_pdf.py --open-browser
```

`make`가 없다면(Mac은 Xcode Command Line Tools 필요) 그냥 다음 명령을 실행하세요.

```bash
python3 trace_exam_pdf.py --open-browser
```

브라우저에서 `http://127.0.0.1:8765` 가 열립니다. (포트가 사용 중이면 자동으로 다음 포트 사용)

---

## 5. 첫 사용 가이드 — 15분 안에 끝내기

### ① 교재 DB 구성 (부교재 PDF 업로드)

1. 첫 화면의 **① 교재 DB 구성** 영역에 부교재 PDF를 **끌어다 놓습니다.** (여러 권 동시 선택 가능)
   - 예: `마플교과서 공통수학1.pdf`, `개념원리 수학1.pdf`, 학교 부교재 프린트 PDF
2. 자동으로 다음 단계가 진행됩니다.
   `문항 판독(OCR) → 해설 생성 → 구조 분석(IR) → 임베딩 → IBF 계산 → 인덱스 저장`
3. 교재별 처리 결과(문항 수)와 전체 교재/문항 수가 표시되고, 상태가 **`준비됨`** 이 되면 DB 완성입니다.
   - 교재 1권 처리에 걸리는 시간은 분량과 모델 속도에 따라 다릅니다(수백 문항 기준 수 분~수십 분).
   - 이미 CLI로 만든 `*.ir3.jsonl`이 `output/` 에 있으면 **자동으로 편입**됩니다.

> 💡 교재 권수가 3권 미만이면 "보편 유형(어디에나 있는 기본 유형)" 필터가 자동으로 비활성화되고 경고가 표시됩니다. 보편 유형 판정까지 원하면 부교재를 3권 이상 올리세요.

### ② 시험지 업로드 → 출처 일치율 확인

1. **② 시험지 분석** 영역에 내신/모의고사 시험지 PDF를 끌어다 놓습니다.
   (DB가 없으면 이 영역은 비활성 상태이며, 안내 문구가 표시됩니다.)
2. 진행률이 표시되고, 완료되면 바로 결과 페이지로 이동합니다.

### ③ 결과 확인 — 3개 페이지

| 페이지 | 주소 | 내용 |
|---|---|---|
| **문항별 출처** | `/` | 문항별 판정 배지·유사도·출처 교재/문항, 클릭 시 **시험지 문항 ↔ 원본 문항 좌우 대조**, 변형 포인트 요약, 다른 후보 Top-N |
| **총평 리포트** | `/report` | 출처 일치율·평균 논리 보존도/표면 계승도, 판정 분포·단원별 대조·표면↔논리 산점도·변형 방식 빈도 차트, 출제 총평/부교재 의존도/변형 패턴/대비 전략, `인쇄 · PDF 저장` |
| **예상 변형 학습** | `/study` | 총평에서 추출한 **출제 설계 DNA**(변형 연산자 강도, 단원 배분, 킬러 공식)와 **출제 DNA 기반 예상 변형 문제**. 객관식/단답형 채점, 힌트, 해설, 원본 시드 비교, 오답만 보기 지원 |
| **교재 DB** | `/corpus` | 인덱싱된 교재 목록·문항 수 확인, 교재 추가 업로드, DB 초기화 |

- 상단 `교재 DB` 탭에서 언제든 부교재를 추가할 수 있고, 추가 후 다시 시험지를 올리면 새 DB 기준으로 매칭됩니다.
- 이전 분석 기록은 상단 드롭다운에서 바로 다시 열 수 있습니다.

---

## 6. CLI로도 쓸 수 있습니다

### 시험지 단건 분석 (웹 UI 없이)

```bash
python3 trace_exam_pdf.py exam.pdf --no-web
python3 trace_exam_pdf.py exam.pdf --open-browser --keep-web   # 분석 후 UI 유지
python3 trace_exam_pdf.py exam.pdf --pages 1-4 --concurrency 8
```

### 교재 인덱스 직접 만들기 (DB를 미리 구축해 두고 싶을 때)

```bash
# 1) 교재 PDF -> 3계층 IR JSONL
python3 pdf_to_3layer_ir.py "교재.pdf" --out-dir ./output

# 2) IR JSONL -> 벡터 인덱스 (여러 권 한 번에)
make index
# = python3 ir3_matcher.py index ./output/*.ir3.jsonl --backend local
```

### 이미 만든 IR로 매칭·리포트만 재실행

```bash
python3 trace_exam_pdf.py ./output/traces/exam.ir3.jsonl --skip-ir
```

### 예상 변형 학습지만 재생성

```bash
python3 exam_dna_studio.py "output/traces/exam.report.json" \
  --count 8 --difficulty balanced
# 옵션: --difficulty {balanced,upper,killer}  --focus-domain "경우의 수"  --focus-book "마플교과서"
```

### pgvector(PostgreSQL) 백엔드

```bash
export DATABASE_URL="postgresql://user:pass@host:5432/postgres"
python3 ir3_matcher.py init-pg --embed-dim 1536
python3 ir3_matcher.py index ./output/*.ir3.jsonl --backend pgvector
python3 trace_exam_pdf.py exam.pdf --backend pgvector
```

---

## 7. 산출물

`TRACE_OUT_DIR`(기본 `./output/traces`) 아래에 시험지별로 저장됩니다.

| 파일 | 설명 |
|---|---|
| `<시험지>.ocr.jsonl` | 페이지별 OCR 결과 (문항·선지·도형 설명) |
| `<시험지>.solved.jsonl` | 해설이 없던 문항의 자동 생성 풀이 |
| `<시험지>.ir3.jsonl` | 문항별 3계층 IR (정규화 슬롯 / 추론 단계 DAG / 불변량·지문) |
| `<시험지>.matches.jsonl` | 문항별 판정·유사도·출처·변형 연산자 |
| `<시험지>.report.md` / `.report.html` | 문항별 상세 리포트 (HTML은 오프라인 열람용) |
| `<시험지>.executive_report.md` / `.executive_report.html` | 시험지 전체 총평 리포트 |
| `<시험지>.report.json` | 위 결과를 담은 전체 상태 스냅샷(재열람·재분석용) |
| `<시험지>.dna_study.json` / `.study.md` / `.study.html` | 출제 DNA + 예상 변형 학습지 |
| `corpus/<교재>.ir3.jsonl`, `corpus/manifest.json` | 교재 DB 원본 IR 및 목록 |
| `../local_index/` (`INDEX_DIR`) | 로컬 벡터 인덱스(`index_meta.json`, `index_vecs.npz`) |

> 중간 결과는 **작업이 끝나는 즉시 한 줄씩 append** 됩니다. 오래 걸리는 작업이 중단되어도 `--resume`으로 이어서 실행할 수 있습니다.

---

## 8. 파이프라인 구조

```
[교재 PDF] ──OCR──▶ 문항 병합 ──해설 생성──▶ 3계층 IR ──임베딩+IBF──▶ 벡터 인덱스(local/pgvector)
                                                                          │
[시험지 PDF] ──OCR──▶ 문항 병합 ──해설 생성──▶ 3계층 IR ──매칭────────────┘
                                                   │
                                                   ├─▶ 변형 Diff(연산자 진단)
                                                   ├─▶ 총평 리포트 + 출제 DNA
                                                   └─▶ 예상 변형 학습지
```

- **매칭 방식**: Layer 1·3 임베딩 + 지문(sparse) 하이브리드 검색 → Layer 2 추론 단계 Max-Sim → **잔여 단계 조합 탐색**(여러 교재 문항의 단계를 합쳐 만든 변형 감지) → **IBF(역교재빈도) 보편 유형 필터** → **시험지 단위 베이즈 재정렬**.
- 판정 라벨: `SINGLE_SOURCE`(단일 출처) · `MULTI_SOURCE_COMBO`(조합 변형) · `UNIVERSAL_TYPE`(보편 유형) · `ORIGINAL_OR_UNKNOWN`(자체 출제/DB 외)

### 파일 구조

| 파일 | 역할 |
|---|---|
| `trace_exam_pdf.py` | **진입점**. 웹 서버 + 시험지 분석 오케스트레이션 |
| `pdf_to_3layer_ir.py` | PDF 렌더링·병렬 Vision OCR·멀티페이지 병합·해설 생성·3계층 IR |
| `ir3_matcher.py` | 임베딩/IBF/인덱스(local·pgvector)/매칭 스코어러/변형 Diff |
| `corpus_manager.py` | 부교재 업로드 → 교재 DB 구축 → 인덱스 재구성·핫스왑 |
| `exam_dna_studio.py` | 출제 DNA 추출 + 예상 변형 문제 생성 |
| `tracer_web_ui.py` | 화면(HTML/CSS/JS)·SSE·업로드 API·오프라인 리포트 생성 |
| `web_ui.py`, `matcher_web_ui.py` | CLI 단독 실행용 진행 상황 모니터(내부용) |
| `env_utils.py` | `.env` 로더 (python-dotenv 없이도 동작) |
| `Makefile` | `make run`, `make index` |

---

## 9. 비용과 주의사항

- **API 비용**: 교재 1권(수백 문항) 인덱싱에 OCR·IR·임베딩 호출이 발생합니다. 처음에는 시험지 1~2장, 교재 1권으로 테스트한 뒤 늘리는 것을 권장합니다.
- **저작권**: 부교재·시험지 PDF는 **본인이 정당하게 사용 권한을 가진 자료**만 업로드하세요. 이 도구는 파일을 외부로 배포하지 않지만, OCR/IR/임베딩을 위해 **PDF 페이지 이미지와 텍스트가 설정한 API 제공자에게 전송**됩니다.
- **도형/그림 문항**: 이미지 정보는 텍스트 설명으로 변환되어 처리됩니다. 그림 의존도가 매우 높은 문항은 OCR 단계에서 `figure_description`이 충실히 채워졌는지 확인하세요.
- **임베딩 모델 변경 금지**: DB를 만든 임베딩 모델과 시험지 매칭에 쓰는 모델이 달라지면 정확도가 깨집니다(차원이 다르면 오류). 모델을 바꾸려면 DB를 다시 만드세요.
- **`--resume`**: 캐시(`.ocr.jsonl`, `.solved.jsonl`, `.ir3.jsonl`, `corpus/manifest.json`)를 재사용합니다. 입력이 바뀌었는데 결과가 그대로면 해당 캐시 파일을 지우고 다시 실행하세요.

---

## 10. 라이선스

[MIT License](LICENSE) © 2026 Jiwon Park
