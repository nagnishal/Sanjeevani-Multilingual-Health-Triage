"""
Speech Service for Project Sanjeevani
Generates base64 encoded MP3 audio responses in Hindi or Telugu using gTTS (with safe fallback).
"""

import base64
import io
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False
    logger.info("gTTS not installed. Speech generation will run in mock/silent mode.")


def text_to_speech_base64(text: str, lang: str = "hi") -> str:
    """
    Converts input text to base64 MP3 audio string.
    """
    if not text or not HAS_GTTS:
        return ""

    # Map language codes for gTTS
    if lang in ["te", "telugu"]:
        gtts_lang = "te"
    elif lang in ["en", "english"]:
        gtts_lang = "en"
    else:
        gtts_lang = "hi"

    try:
        tts = gTTS(text=text, lang=gtts_lang, slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        audio_bytes = fp.read()
        return base64.b64encode(audio_bytes).decode('utf-8')
    except Exception as e:
        logger.warning(f"gTTS audio generation warning: {e}")
        return ""
