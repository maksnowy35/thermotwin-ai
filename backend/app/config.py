from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "ThermoTwin AI"
    database_url: str = "sqlite+aiosqlite:///./thermotwin.db"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    # built frontend (Vite dist) served by FastAPI in the single-container deployment
    static_dir: str | None = None
    log_level: str = "INFO"

    max_sessions: int = 12
    session_idle_timeout_s: float = 900.0
    stream_interval_s: float = 0.25
    default_speed: float = 10.0
    max_speed: float = 60.0
    # share of every stream tick the simulation may use before the governor slows sim time down
    cpu_budget_fraction: float = 0.6

    copilot_provider: str = "auto"  # auto | local | openai | anthropic
    openai_base_url: str | None = None  # e.g. http://localhost:11434/v1 for Ollama
    openai_api_key: str | None = None
    openai_model: str | None = None
    local_llm_default_model: str = "qwen3.5:9b"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    llm_timeout_s: float = 90.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
