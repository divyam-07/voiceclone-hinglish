"""
Text preprocessing and language detection for Hinglish TTS.

Strategy for XTTS v2:
  - Devanagari input        → language='hi'
  - Roman/ASCII input       → language='en'   (Indian accent comes from speaker embedding)
  - Mixed Devanagari+Roman  → split, synthesize each segment, merge audio

No hardcoded word lists — language is detected via script analysis and the
`langdetect` library (Google's CLD2), with num2words for number normalization.
"""

import re
import unicodedata

# Lazy imports so users don't pay the load cost unless needed
_langdetect_available = None
_num2words_available = None


def _try_import_langdetect():
    global _langdetect_available
    if _langdetect_available is None:
        try:
            import langdetect  # noqa: F401
            _langdetect_available = True
        except ImportError:
            _langdetect_available = False
    return _langdetect_available


def _try_import_num2words():
    global _num2words_available
    if _num2words_available is None:
        try:
            import num2words  # noqa: F401
            _num2words_available = True
        except ImportError:
            _num2words_available = False
    return _num2words_available


# ── Script detection ──────────────────────────────────────────────────────────

def has_devanagari(text):
    """True if text contains any Devanagari characters."""
    return bool(re.search(r'[ऀ-ॿ]', text))


def has_roman(text):
    """True if text contains ASCII Latin letters."""
    return bool(re.search(r'[a-zA-Z]', text))


def devanagari_ratio(text):
    """Fraction of alphabetic characters that are Devanagari."""
    devanagari = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    latin = sum(1 for c in text if c.isalpha() and c.isascii())
    total = devanagari + latin
    return devanagari / total if total else 0.0


# ── Language detection ────────────────────────────────────────────────────────

def detect_language(text):
    """
    Return the XTTS v2 language code for the given text.

    Rules:
    - Pure Devanagari (>80% Devanagari letters)   → 'hi'
    - Mixed or pure Roman (includes Hinglish)      → 'en'
      The Indian accent is carried by the speaker embedding, not the language code.
    - Falls back to langdetect for ambiguous cases; if not installed, defaults to 'en'.

    XTTS v2 expects 'hi' only for Devanagari script. Romanized Hinglish like
    "bhai yaar sun" must be sent as 'en' — the model reads Roman text phonetically.
    """
    if not text.strip():
        return 'en'

    deva_ratio = devanagari_ratio(text)

    if deva_ratio > 0.8:
        return 'hi'

    if deva_ratio < 0.1:
        # Fully Roman — use langdetect to decide if it reads better as 'hi' or 'en',
        # but for Roman-script Hinglish always use 'en' (XTTS can't read Roman as 'hi').
        if _try_import_langdetect():
            try:
                from langdetect import detect as ld_detect, LangDetectException
                code = ld_detect(text)
                # langdetect may return 'hi' for Romanized Hindi but XTTS needs 'en' for it
                # Map: anything detected as an Indic variant → still use 'en' for XTTS v2
                return 'en'
            except Exception:
                pass
        return 'en'

    # Mixed script: pick whichever dominates
    return 'hi' if deva_ratio >= 0.5 else 'en'


def split_by_script(text):
    """
    Split mixed-script text into (segment, language) tuples.
    Useful for generating mixed Devanagari+Roman text segment-by-segment.

    Example:
      "यार bhai kya scene hai?" →
        [("यार", "hi"), ("bhai kya scene hai?", "en")]
    """
    # Tokenise into Devanagari runs vs Roman runs
    parts = re.split(r'([ऀ-ॿ]+)', text)
    segments = []
    buffer_en, buffer_hi = [], []

    def flush(lang):
        buf = buffer_hi if lang == 'hi' else buffer_en
        joined = ' '.join(buf).strip()
        if joined:
            segments.append((joined, lang))
        buf.clear()

    for part in parts:
        if re.search(r'[ऀ-ॿ]', part):
            if buffer_en:
                flush('en')
                buffer_en.clear()
            buffer_hi.append(part.strip())
        else:
            stripped = part.strip()
            if stripped:
                if buffer_hi:
                    flush('hi')
                    buffer_hi.clear()
                buffer_en.append(stripped)

    for lang, buf in [('hi', buffer_hi), ('en', buffer_en)]:
        joined = ' '.join(buf).strip()
        if joined:
            segments.append((joined, lang))

    return segments if segments else [(text, detect_language(text))]


# ── Text normalization ────────────────────────────────────────────────────────

def _expand_numbers(text, lang='en'):
    """
    Replace digits with spoken words so TTS doesn't mispronounce them.
    Uses num2words if available, otherwise leaves numbers as-is.
    """
    if not _try_import_num2words():
        return text

    from num2words import num2words
    nw_lang = 'hi' if lang == 'hi' else 'en_IN'

    def replace_match(m):
        raw = m.group(0).replace(',', '')
        try:
            return num2words(int(raw), lang=nw_lang)
        except Exception:
            try:
                return num2words(float(raw), lang=nw_lang)
            except Exception:
                return m.group(0)

    # Match integers and decimals, with optional thousands separators
    return re.sub(r'\b\d[\d,]*(?:\.\d+)?\b', replace_match, text)


_COMMON_ABBREVS = {
    r'\bdr\b':   'doctor',
    r'\bmr\b':   'mister',
    r'\bmrs\b':  'missus',
    r'\bms\b':   'miss',
    r'\bprof\b': 'professor',
    r'\bpls\b':  'please',
    r'\bplz\b':  'please',
    r'\bthx\b':  'thanks',
    r'\bthnk\b': 'thank',
    r'\bu\b':    'you',
    r'\br\b':    'are',
    r'\bngl\b':  'not gonna lie',
    r'\btbh\b':  'to be honest',
    r'\bbtw\b':  'by the way',
    r'\bidk\b':  'I don\'t know',
    r'\bimo\b':  'in my opinion',
    r'\bomg\b':  'oh my god',
    r'\blol\b':  'laughing out loud',
}


def clean_text(text, expand_nums=True):
    """
    Normalize text for TTS input.
      - Unicode NFC normalization
      - Collapse whitespace
      - Expand common abbreviations
      - Optionally expand digits to words
    """
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'\s+', ' ', text).strip()

    for pattern, replacement in _COMMON_ABBREVS.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    if expand_nums:
        lang = detect_language(text)
        text = _expand_numbers(text, lang)

    return text


# ── Text splitting ────────────────────────────────────────────────────────────

def split_long_text(text, max_chars=200):
    """
    Split text at sentence boundaries so each chunk fits XTTS v2's context window.
    Returns a list of non-empty strings (always at least one element).
    """
    if len(text) <= max_chars:
        return [text]

    # Sentence-ending punctuation including Devanagari danda (।)
    sentences = re.split(r'(?<=[।.!?])\s+', text)
    chunks, current = [], ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= max_chars:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            if len(sentence) > max_chars:
                # Fallback: split on clause-level punctuation
                parts = re.split(r'(?<=[,;،])\s+', sentence)
                for part in parts:
                    if len(current) + len(part) + 1 <= max_chars:
                        current = (current + " " + part).strip()
                    else:
                        if current:
                            chunks.append(current)
                        current = part
            else:
                current = sentence

    if current:
        chunks.append(current)

    return [c for c in chunks if c] or [text]
