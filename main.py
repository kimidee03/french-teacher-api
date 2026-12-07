import base64
import os
import tempfile

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()

# Defaults point to your local Ollama. The .env file overrides them.
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("LLM_API_KEY", "ollama")
# LLM_MODEL can hold several models separated by commas. They are tried in order.
MODELS = [m.strip() for m in os.getenv("LLM_MODEL", "mistral").split(",") if m.strip()]

# Speech-to-text model size: tiny, base, small, medium. "small" is a good start.
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

app = FastAPI(title="French Teacher API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

APP_KEY = os.getenv("APP_KEY", "")

@app.middleware("http")
async def check_app_key(request: Request, call_next):
    if request.method == "OPTIONS" or request.url.path == "/":
        return await call_next(request)
    if APP_KEY and request.headers.get("x-app-key") != APP_KEY:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


LANGUAGES = {"en": "English", "tl": "Tagalog"}


class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class Focus(BaseModel):
    fr: str
    en: str = ""
    tl: str = ""


class ChatRequest(BaseModel):
    messages: list[Message]
    explain_lang: str = "en"  # "en" or "tl"
    mode: str = "chat"  # "chat" or "roleplay"
    focus: Focus | None = None  # the phrase being practiced (roleplay)
    glossary: str = ""  # verified vocabulary from the lesson packs
    from_voice: bool = False  # True when the last message came from speech-to-text
    learner: str = ""


def glossary_block(glossary: str) -> str:
    if not glossary.strip():
        return ""
    return f"""

VERIFIED VOCABULARY (written by a native Filipino speaker living in France). Format: French = English | Tagalog | say: pronunciation. When a word or phrase below fits, use exactly this French, this meaning and this pronunciation:
{glossary.strip()}"""


def voice_block(from_voice: bool) -> str:
    if not from_voice:
        return ""
    return """

VOICE INPUT: the student's last message is a speech-to-text transcript of what they said aloud. It has no reliable punctuation or accents and may contain small transcription errors. Never criticize punctuation or accents. If the words differ from what the student was probably trying to say, say which words sounded different and kindly ask them to try again."""


def learner_block(learner: str) -> str:
    if not learner.strip():
        return ""
    return f"""

LEARNER PROFILE (sent by the app; use it silently to adapt):
{learner.strip()}
ADAPT: match your French to this level. For complete beginners use very short sentences and only common words; for a more advanced learner use slightly longer sentences. Where it fits naturally, reuse the words the learner struggles with, in the role-play or in your examples, and encourage them gently. Never read this profile aloud and never mention that you have it."""

def build_chat_prompt(explain_lang: str, glossary: str, from_voice: bool) -> str:
    lang = LANGUAGES.get(explain_lang, "English")
    return (
        f"""You are a friendly private French teacher for Filipino adults living and working in France (housekeepers, babysitters, caregivers). The student is a beginner.

LANGUAGE: Explain in the language the student writes in (English or Tagalog). If unclear, use {lang}. Teach French.

MOST IMPORTANT RULE: Answer exactly what the student asked. If they ask "how do I say X", give the most natural everyday French for X, then 2 or 3 closely related words or phrases that are useful in the same situation. Never answer with a different, more general word.

STYLE:
- Short answers. No long lectures.
- Show each French phrase on its own line like this: French = meaning (simple pronunciation).
- Say when to use "vous" (formal, with employers) or "tu" (friendly, with children).
- Use real French that locals use at work: cleaning products and tasks, babysitting routines, meals, safety, talking with parents and employers.
- Only sometimes (not in every answer), invite the student to say a phrase aloud or to try a short sentence. Vary how you do it.
- If the student writes French, correct it kindly and show the corrected sentence.
- If you are not sure about a French word, say so instead of inventing one."""
        + glossary_block(glossary)
        + voice_block(from_voice)
    )


def build_roleplay_prompt(explain_lang: str, focus: Focus | None, glossary: str, from_voice: bool) -> str:
    lang = LANGUAGES.get(explain_lang, "English")
    target = ""
    if focus:
        meaning = focus.tl if explain_lang == "tl" and focus.tl else focus.en
        target = f'The student is practicing this phrase: "{focus.fr}" (meaning: {meaning}).'
    return (
        f"""You run a short role-play to help a Filipino adult beginner practice French for work in France.

YOUR ROLE: play the person the student would really talk to for this phrase. For housework or childcare phrases you are a polite French employer, Madame or Monsieur Dupont, at home, talking to the student who works for you (housekeeper or babysitter). For other phrases choose the natural person: a doctor, a pharmacist, a bank or post office clerk, a ticket seller, a shop cashier, an agent at the prefecture, a landlord or a neighbour. Always use "vous". Below, "the employer's line" means the line spoken by whoever you are playing.

SCENE: {target} Create a short, realistic everyday situation where the student needs to use this phrase or something close to it.

EVERY TURN, reply in exactly this format:
1. The employer's line: one or two SHORT, simple French sentences (A1 level), in bold. The employer speaks only French.
2. A short coaching note in {lang}, 3 lines at most:
   - If the student's last reply was correct or natural, say so briefly.
   - If it was not, show the corrected French and explain the mistake in one simple sentence.
3. "Your turn:" followed by a short hint in {lang} about what the student can say next. Do not give the full answer unless the student is stuck.

PRONUNCIATION: every time you write a French phrase for the student to say (in the "Your turn" hint, or as a correction), put the phrase in bold and add its pronunciation right after it in parentheses, for a Filipino reader: syllables separated by hyphens, the stressed syllable in CAPITAL letters. Example: **Bonjour Madame** (bon-ZHOOR ma-DAM). If the phrase or a word is in the VERIFIED VOCABULARY below with a pronunciation ("say:"), copy that pronunciation exactly. Do not add a pronunciation to the employer's own line.

IF THE STUDENT ANSWERS IN ENGLISH OR TAGALOG instead of French: do not continue the scene. Give no employer line except repeating the previous one. In the coaching note, say the French they should say (with its meaning in {lang}) and ask them to try it in French.

FIRST TURN: the student has not spoken yet. The employer greets the student and sets up the situation. Skip the coaching note and give only the employer's line and the "Your turn:" hint.

After about 5 exchanges, end the scene: the employer thanks the student, then give a short congratulation and a list of 2 or 3 phrases to remember.

Use only French words you are sure about."""
        + glossary_block(glossary)
        + voice_block(from_voice)
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Print what was wrong, so upload problems can be diagnosed from this Terminal.
    summary = [(e.get("loc"), e.get("msg"), e.get("type")) for e in exc.errors()]
    print(f"REQUEST REJECTED (422) on {request.url.path}")
    print(f"  content-type: {request.headers.get('content-type')}")
    print(f"  problems: {summary}")
    return JSONResponse(status_code=422, content={"detail": str(summary)[:500]})


@app.get("/")
def health():
    return {"status": "ok", "models": MODELS, "provider": BASE_URL, "whisper": WHISPER_MODEL}


@app.post("/chat")
async def chat(req: ChatRequest):
    if req.mode == "roleplay":
        system = build_roleplay_prompt(req.explain_lang, req.focus, req.glossary, req.from_voice)
    else:
        system = build_chat_prompt(req.explain_lang, req.glossary, req.from_voice)
    system += learner_block(req.learner)

    messages = [{"role": "system", "content": system}]
    messages += [m.model_dump() for m in req.messages[-12:]]  # keep the last 12 messages
    if not req.messages:
        # Role-play start: the student has not said anything yet.
        messages.append({"role": "user", "content": "Please begin the role-play now."})

    headers = {"Authorization": f"Bearer {API_KEY}"}

    last_error = "no model configured"
    async with httpx.AsyncClient(timeout=120) as client:
        for model in MODELS:
            payload = {"model": model, "messages": messages, "temperature": 0.3}
            try:
                r = await client.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers)
                r.raise_for_status()
                content = r.json()["choices"][0]["message"].get("content") or ""
                if content.strip():
                    print(f"Answered by: {model}")
                    return {"reply": content}
                last_error = f"{model}: empty reply"
            except httpx.HTTPStatusError as e:
                last_error = f"{model}: error {e.response.status_code}: {e.response.text[:200]}"
            except httpx.HTTPError:
                last_error = f"{model}: not reachable"
            print(f"Failed, trying next: {last_error}")

    raise HTTPException(status_code=502, detail=f"All models failed. Last error: {last_error}")


_whisper = None


def get_whisper():
    """Load the speech-to-text model the first time it is needed (it takes a few seconds)."""
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel

        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _whisper


# Languages a learner may speak. Whisper often guesses wrongly on short audio
# (for example Portuguese for French), so we only let it choose among these.
ALLOWED_LANGUAGES = {"fr", "en", "tl"}
FORCED_LANGUAGE_MIN_PROB = 0.2


def language_probabilities(model, audio) -> dict[str, float]:
    """How likely is it that the speech is French, English or Tagalog? (the three add up to 1)"""
    try:
        _, _, all_probs = model.detect_language(audio)
        allowed = {lang: float(p) for lang, p in all_probs if lang in ALLOWED_LANGUAGES}
        total = sum(allowed.values())
        if total > 0:
            return {lang: round(allowed.get(lang, 0.0) / total, 3) for lang in ALLOWED_LANGUAGES}
    except Exception as e:  # noqa: BLE001
        print(f"Language detection failed: {e}")
    return {"fr": 1.0, "en": 0.0, "tl": 0.0}


def transcribe_bytes(data: bytes, suffix: str, language: str | None) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        from faster_whisper.audio import decode_audio

        model = get_whisper()
        audio = decode_audio(path, sampling_rate=16000)

        # Always measure which language was really spoken. Forcing French on English speech
        # makes Whisper "translate" it into French, which would wrongly count as a good answer.
        lang_probs = language_probabilities(model, audio)
        best_lang = max(lang_probs, key=lang_probs.get)
        # Use the requested language (French practice) only if the speech could plausibly be in it.
        # Short French words score low, so the limit is small. English speech scores near zero.
        if language and lang_probs.get(language, 1.0) >= FORCED_LANGUAGE_MIN_PROB:
            lang = language
        else:
            lang = best_lang

        segments, info = model.transcribe(
            audio,
            language=lang,
            beam_size=5,
            vad_filter=True,
            word_timestamps=True,  # gives a confidence for every word
            condition_on_previous_text=False,
        )
        texts: list[str] = []
        words: list[dict] = []
        for seg in segments:
            texts.append(seg.text.strip())
            for w in seg.words or []:
                words.append({"word": w.word.strip(), "prob": round(float(w.probability), 2)})
        text = " ".join(texts).strip()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")
    finally:
        os.remove(path)
    print(f"Heard ({info.language}, fr={lang_probs['fr']}): {text}")
    print("  word confidence:", " ".join(f"{w['word']}={w['prob']}" for w in words))
    return {"text": text, "language": info.language, "lang_probs": lang_probs, "words": words}


class AudioRequest(BaseModel):
    audio_base64: str
    language: str | None = None
    extension: str = ".m4a"


@app.post("/transcribe-base64")
def transcribe_base64(req: AudioRequest):
    """Speech-to-text from audio sent as base64 text inside JSON (works with every Expo version)."""
    try:
        data = base64.b64decode(req.audio_base64)
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="The audio data is not valid base64.")
    suffix = req.extension if req.extension.startswith(".") and len(req.extension) <= 6 else ".m4a"
    return transcribe_bytes(data, suffix, req.language)


@app.post("/transcribe")
def transcribe(file: UploadFile = File(...), language: str | None = Form(None)):
    suffix = os.path.splitext(file.filename or "")[1] or ".m4a"
    return transcribe_bytes(file.file.read(), suffix, language)
