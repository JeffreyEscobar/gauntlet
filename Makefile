.PHONY: install test lint replay record gate demo-gif

install:
	python -m venv .venv && .venv/bin/pip install -e ".[dev]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests && .venv/bin/mypy src

# Free: replays the committed cassettes. No API key needed.
replay:
	.venv/bin/gauntlet run --prompt v1 --mode replay
	.venv/bin/gauntlet run --prompt v2 --mode replay

# Costs money: calls the API and saves every reply to cassettes/.
record:
	.venv/bin/gauntlet run --prompt v1 --mode record
	.venv/bin/gauntlet run --prompt v2 --mode record
	.venv/bin/gauntlet calibrate --mode record

gate:
	.venv/bin/gauntlet gate results/v1.json results/v2.json

demo-gif:
	.venv/bin/python scripts/termgif.py --out docs/demo.gif --title "gauntlet" \
		--prompt "gauntlet run --prompt v2 && gauntlet gate results/v1.json results/v2.json" \
		--cols 110 --rows 40 -- bash scripts/demo.sh
