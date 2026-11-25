.PHONY: run test live

run:
	uv run python agent.py

test:
	uv run pytest -v -x $(if $(K),-k "$(K)")

live:
	LIVE=1 uv run pytest -v -x -k live
