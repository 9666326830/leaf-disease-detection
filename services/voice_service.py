from __future__ import annotations

import hashlib
from pathlib import Path


def generate_audio(text: str, language_code: str, output_dir: Path) -> tuple[str | None, str | None]:
    try:
        from gtts import gTTS
    except ImportError:
        return None, "Voice output needs gTTS. Install it with: pip install gTTS"

    output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{language_code}:{text}".encode("utf-8")).hexdigest()[:16]
    output_path = output_dir / f"advisory_{digest}.mp3"
    if output_path.exists():
        return output_path.name, None

    try:
        gTTS(text=text, lang=language_code).save(str(output_path))
    except Exception as exc:
        return None, f"Voice generation failed: {exc}"
    return output_path.name, None
