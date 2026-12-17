# Deploying ThermoTwin AI

The production image is one container: FastAPI serves the API, the SSE stream and the built React
app on a single port (`$PORT`). SQLite lives in `/app/data`. Health check: `GET /api/health`.
Measured footprint: about 130 MB RAM with two live sessions.

Hosting landscape checked in December 2026:

| Host | Free? | Notes |
|---|---|---|
| Render | Yes, no card | 512 MB, a fraction of a CPU, sleeps after 15 min idle (first visit then waits ~1 min). `render.yaml` included. |
| Railway | One-time $5 trial, then $5/month | Better CPU; `railway.json` included. |
| Fly.io | No free tier for new users | Pay-as-you-go; `fly.toml` included (Warsaw region, scale-to-zero). |
| Hugging Face Spaces | Docker Spaces now need a paid plan | Not recommended for this project. |

## Render (recommended for a CV link)

1. Push the repository to GitHub (`git init`, commit, create the repo, push).
2. In Render: **New → Blueprint**, select the repository. Render reads `render.yaml`, builds the
   Dockerfile and starts the free web service.
3. Open `https://thermotwin-ai.onrender.com` (or the name Render assigns) and check `/api/health`.

Optional: add `ANTHROPIC_API_KEY` in the service's Environment tab to switch the copilot from the
offline engine to an LLM. On the free CPU the stream governor slows simulated time when needed; the
top bar shows the effective speed.

## Railway

1. **New project → Deploy from GitHub repo**; Railway detects `railway.json` and the Dockerfile.
2. **Settings → Networking → Generate domain.**

## Fly.io

```bash
fly launch --no-deploy --copy-config   # keeps fly.toml, asks for an app name
fly deploy
```

## Your own machine

```bash
docker compose up --build                       # http://localhost:8000
docker compose --profile llm up --build         # plus Ollama on the NVIDIA GPU
docker compose exec ollama ollama pull qwen3.5:9b
```

With the `llm` profile, set `OPENAI_BASE_URL=http://ollama:11434/v1` and `OPENAI_MODEL=qwen3.5:9b`
for the `app` service (for example in a `.env` file next to `docker-compose.yml`).

## Environment variables

See `.env.example`. All are optional; without an LLM configured the copilot answers with its
offline engine.
