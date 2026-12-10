PYTHON ?= python3

.PHONY: run index

run:
	$(PYTHON) trace_exam_pdf.py --open-browser

index:
	$(PYTHON) ir3_matcher.py index ./output/*.ir3.jsonl --backend local
