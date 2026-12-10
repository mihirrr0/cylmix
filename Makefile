.PHONY: test lint

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

# The paper: its figures and tables from the committed results, then the PDF.
.PHONY: paper

paper:
	uv run python scripts/09_paper_assets.py
	mkdir -p paper/build && tectonic --keep-logs --keep-intermediates --outdir paper/build paper/main.tex
	cp paper/build/main.pdf paper/main.pdf
