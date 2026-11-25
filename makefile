.PHONY: run debug test live

run:
	uv run python agent.py

debug:
	DEBUG=1 uv run python agent.py

test:
	uv run pytest -v -x $(if $(K),-k "$(K)")

live:
	LIVE=1 uv run pytest -v -x -k live
