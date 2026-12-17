.PHONY: install backend frontend test lint benchmark build docker

install:
	cd backend && python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest hypothesis ruff mypy
	cd frontend && npm ci

backend:
	cd backend && .venv/bin/uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

test:
	cd backend && .venv/bin/pytest

lint:
	cd backend && .venv/bin/ruff check . && .venv/bin/mypy physics control sim ai db app
	cd frontend && npm run typecheck

benchmark:
	cd backend && .venv/bin/python scripts/benchmark.py

build:
	cd frontend && npm run build

docker:
	docker compose up --build
