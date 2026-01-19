"""
Gemini LLM wrapper (server-side).
- Uses GOOGLE_API_KEY or GEMINI_API_KEY from environment.
- Provides a minimal `suggest` method for screen summaries.
"""
from __future__ import annotations
import os
from typing import Optional, Dict

try:
    import google.generativeai as genai
except Exception:  # Library may not be installed yet
    genai = None


class GeminiLLM:
    def __init__(self, model: str | None = None):
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.enabled = bool(self.api_key and genai is not None)
        self.model_name = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

        if self.enabled:
            genai.configure(api_key=self.api_key)
            try:
                self.model = genai.GenerativeModel(self.model_name)
            except Exception:
                # Fallback to a safe default
                self.model = genai.GenerativeModel("gemini-2.5-flash-lite")
        else:
            self.model = None

    def is_available(self) -> bool:
        return self.enabled

    def suggest(self, screen_summary: str) -> Optional[str]:
        """Return a brief suggestion string, or None."""
        if not self.enabled:
            return None

        prompt = (
            "You are a phone assistant observing the current screen. "
            "Given the summary below, suggest one helpful next step in 1 concise sentence. "
            "If no suggestion, reply exactly with NO_SUGGESTION.\n\n"
            f"Screen summary:\n{screen_summary}\n"
        )

        try:
            resp = self.model.generate_content(prompt)
            text = (resp.text or "").strip()
            if not text or text == "NO_SUGGESTION":
                return None
            # Keep it short
            return text[:200]
        except Exception:
            return None
