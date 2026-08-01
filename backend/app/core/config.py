from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/sentellent"
    sync_database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/sentellent"

    # OpenAI
    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # Google OAuth
    google_client_id: str = ""
    google_client_secret: str = ""
    oauth_redirect_url: str = "http://localhost:8000/api/auth/callback"

    # App
    session_secret: str = "change-me-in-prod"
    frontend_url: str = "http://localhost:3000"
    env: str = "local"

    # Ingestion
    news_refresh_cron_minutes: int = 60
    screener_base_url: str = "https://www.screener.in"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
