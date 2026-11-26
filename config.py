"""Application configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Telegram
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
_raw_ids = os.getenv("ALLOWED_USER_IDS", "").strip()
ALLOWED_USER_IDS: set[int] = {
    int(uid.strip()) for uid in _raw_ids.split(",") if uid.strip().isdigit()
}

# Primary AI: Google Gemini (supports 2 keys x 5-model cascade)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_KEY_2: str = os.getenv("GEMINI_API_KEY_2", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
_raw_models = os.getenv(
    "GEMINI_MODELS",
    "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash",
).strip()
GEMINI_MODELS: list[str] = [m.strip() for m in _raw_models.split(",") if m.strip()]
if GEMINI_MODEL and GEMINI_MODEL not in GEMINI_MODELS:
    GEMINI_MODELS.insert(0, GEMINI_MODEL)

# Fallback AI 1: Groq
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

# Fallback AI 2: OpenRouter (free-tier text + vision fallback)
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()

# Obsidian Vault & Local State
OBSIDIAN_VAULT_PATH: Path = Path(os.getenv("OBSIDIAN_VAULT_PATH", r"E:\GS")).expanduser()
CA_FOLDER_NAME: str = "1 CURRENT AFFAIRS"
STATE_FILE: Path = BASE_DIR / "bot_state.json"
TEMP_DIR: Path = BASE_DIR / "tmp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# Quiz Settings
QUIZ_MODE: str = os.getenv("QUIZ_MODE", "both").strip().lower()
QUIZ_DAY: str = os.getenv("QUIZ_DAY", "tue").strip().lower()
QUIZ_TIME: str = os.getenv("QUIZ_TIME", "20:00").strip()
QUIZ_NUM_QUESTIONS: int = int(os.getenv("QUIZ_NUM_QUESTIONS", "15"))
AUTO_QUIZ_ON_PDF: bool = os.getenv("AUTO_QUIZ_ON_PDF", "false").strip().lower() in ("1", "true", "yes")

# PDF Processing
MAX_PDF_SIZE_MB: int = 20
HYBRID_PAGE_THRESHOLD: int = 5
PAGES_PER_BATCH: int = 5


def _is_valid_key(val: str, placeholder: str) -> bool:
    return bool(val) and val != placeholder


def validate_config() -> None:
    """Validate required credentials before running the bot."""
    missing = []
    if not _is_valid_key(TELEGRAM_BOT_TOKEN, "your_telegram_bot_token_here"):
        missing.append("TELEGRAM_BOT_TOKEN")
    if (
        not _is_valid_key(GEMINI_API_KEY, "your_gemini_api_key_here")
        and not _is_valid_key(GEMINI_API_KEY_2, "your_second_gemini_api_key_here")
        and not _is_valid_key(GROQ_API_KEY, "your_groq_api_key_here")
    ):
        missing.append("GEMINI_API_KEY (or GROQ_API_KEY fallback)")
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and fill in your credentials."
        )
