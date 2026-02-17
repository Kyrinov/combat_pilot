from __future__ import annotations

from pathlib import Path
from typing import Final

# Application paths
BASE_DIR: Final[Path] = Path(__file__).parent.parent
PROJECT_ROOT: Final[Path] = BASE_DIR.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
VECTORS_DIR: Final[Path] = DATA_DIR / "vectors"
REFERENCE_DIR: Final[Path] = DATA_DIR / "reference"


# Configuration
class Settings:
    """Application settings."""

    app_name: str = "TACOPS — Tactical Combat Operations Decision Support"
    version: str = "0.1.0"
    description: str = "LLM-powered tactical advisor for CAF commanders"

    # Server
    host: str = "0.0.0.0"
    hotreload_port: int = 5000
    production_port: int = 8080

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "glm-4.7-flash:q8_0"

    # Database
    database_url: str = f"sqlite+aiosqlite:///{PROJECT_ROOT / 'tacops.db'}"

    # CORS
    allowed_origins: list[str] = ["http://localhost:5000", "http://localhost:8080"]

    # Rate limiting
    rate_limit: str = "10/minute"

    # GCWeb
    gcweb_theme_path: str = "/static/css/gcweb-base.css"

    # RAG
    rag_index_dir: str = str(VECTORS_DIR)


settings: Final[Settings] = Settings()
