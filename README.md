# UPSC CSE Current Affairs → Obsidian Bot

Telegram bot that converts Current Affairs PDFs into **UPSC CSE GS-wise Obsidian notes** (`GS1`, `GS2`, `GS3`, `GS4`, `Prelims`), **Mains Practice Questions with Model Answer Points**, and **Prelims-style Statement MCQs**.

## Architecture & Highlights
- **Primary AI:** Google Gemini (`gemini-2.5-flash`) with native PDF understanding (reads tables, charts & scanned PDFs).
- **Automatic Fallback AI:** Groq (`openai/gpt-oss-120b`) if Gemini hits free-tier rate/quota limits.
- **Smart Hybrid PDF Processing:** Native Gemini PDF for ≤ 25 pages; automatic 20-page PDF batching for 50–150+ page monthly magazines; text extraction fallback for Groq; temp PDFs deleted immediately.
- **UPSC CSE Syllabus Mapping:** Notes organized into `Current Affairs/GS1`, `GS2`, `GS3`, `GS4`, and `Prelims`, plus `Daily Index/` and `Weekly Quizzes/`.
- **Dual Mode:**
  - **Local Mode (`bot.py`):** Always-on polling bot saving directly to `E:\GS` with Sunday 20:00 IST scheduled quiz.
  - **Cloud Mode (`run_once.py` + `.github/workflows/ca_bot.yml`):** GitHub Actions runs every 30 min (and Sundays 20:00 IST for weekly quiz), saving to `./obsidian_vault` for Obsidian Git sync.

## Setup (Windows)
1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Fill in your keys in `.env`:
   - `TELEGRAM_BOT_TOKEN` (from `@BotFather`)
   - `GEMINI_API_KEY` (primary AI, from Google AI Studio)
   - `GROQ_API_KEY` (optional fallback, from Groq Console)
   - `ALLOWED_USER_IDS=781339991`
   - `OBSIDIAN_VAULT_PATH=E:\GS`
3. Run locally:
   ```powershell
   .\.venv\Scripts\python.exe bot.py
   ```

## GitHub Actions Secrets (for Cloud Mode)
Add these in **Repo Settings → Secrets and variables → Actions**:
- `TELEGRAM_BOT_TOKEN`
- `GEMINI_API_KEY`
- `GROQ_API_KEY` *(optional fallback)*
- `ALLOWED_USER_IDS`
