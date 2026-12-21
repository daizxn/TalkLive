.PHONY: backend-install backend-dev frontend-install frontend-dev test smoke build

backend-install:
	cd backend && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev,bge]"

backend-dev:
	cd backend && .venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

test:
	cd backend && .venv/bin/python -m pytest -q

smoke:
	cd backend && .venv/bin/python scripts/rtc_smoke.py

build:
	cd frontend && npm run build
