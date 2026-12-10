.PHONY: test lint

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

# The paper: its figures and tables from the committed results, then two PDFs:
# main.pdf without line numbers and main_line_numbers.pdf with them.
.PHONY: paper

paper:
	uv run python scripts/09_paper_assets.py
	mkdir -p paper/build && tectonic --keep-logs --keep-intermediates --outdir paper/build paper/main.tex
	tectonic --keep-logs --keep-intermediates --outdir paper/build paper/main_line_numbers.tex
	cp paper/build/main.pdf paper/main.pdf
	cp paper/build/main_line_numbers.pdf paper/main_line_numbers.pdf
