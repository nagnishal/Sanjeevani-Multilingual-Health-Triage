"""
FastAPI Server for Project Sanjeevani (Track 2 - Multilingual Health Triage)
Provides REST endpoints for ESI triage evaluation, PHC routing, emergency alerts, and static asset delivery.
Supports both /api/triage and /api/process_triage endpoints.

Pipeline order:
  [1] determine_triage_override  → hard deterministic ESI 1/2 intercepts
  [2] pre_route_triage_interceptor → pediatric, ESI 3/4, guardrail intercepts
  [3] SanjeevaniEngine.process_triage() → live Gemma 4 cloud inference
  [4] extract_clean_triage_json → robust JSON extraction + disclaimer injection
  [5] text_to_speech_base64 → gTTS audio response (base64 MP3)
  [6] execute_tool_call → native function call (find_nearby_phc / trigger_emergency_escalation)
"""

import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from typing import Optional, Dict, Any
import logging

from sanjeevani_engine import SanjeevaniEngine, pre_route_triage_interceptor, extract_clean_triage_json, HINDI_DISCLAIMER, TELUGU_DISCLAIMER, ENGLISH_DISCLAIMER
from health_service import trigger_emergency_escalation, find_nearby_phc
from speech_service import text_to_speech_base64

logger = logging.getLogger("sanjeevani.server")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Project Sanjeevani — Track 2 Multilingual Health Triage API",
    description="Build with Gemma 4 Hackathon — Multilingual Primary Healthcare Triage & PHC Routing",
    version="2.2.0"
)

# Shared engine instance (avoids re-instantiating client on each request)
_engine = SanjeevaniEngine(model_name="gemini-3.6-flash")

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: Expanded deterministic safety router (ESI 1 / ESI 2 hard intercepts)
# Implements the explicit clinical safety boundary requested by user.
# ──────────────────────────────────────────────────────────────────────────────
def determine_triage_override(text_input: str, state: str = "Telangana", district: str = "Warangal", lang: str = "hi") -> Optional[Dict[str, Any]]:
    """
    Deterministic pre-filter for absolute life-threatening emergencies.
    Runs BEFORE the Gemma 4 model call to guarantee correct routing for
    ESI 1 (Resuscitation) and ESI 2 (Emergent) conditions.
    Returns a fully structured API response dict, or None to pass through.
    """
    text_clean = text_input.lower()
    disclaimer = TELUGU_DISCLAIMER if lang == "te" else (ENGLISH_DISCLAIMER if lang == "en" else HINDI_DISCLAIMER)

    # ── LEVEL 1: Life-Threatening Resuscitation ──────────────────────────────
    RESUSCITATION_KEYWORDS = [
        "सांस नहीं", "सांस नही", "breath nahi", "breathing nahi",
        "तेज दर्द", "तेज़ दर्द",
        "छाती में दर्द", "सीने में दर्द", "chest pain", "chest dard",
        "choking", "gala band", "गला बंद",
        "बेहोश", "unconscious", "behosh",
        "दिल का दौरा", "heart attack",
        # Telugu phonetic equivalents
        "gunde noppi", "udiripovadam", "usiripoyindi",
        # English
        "difficulty breathing", "cannot breathe", "severe chest pain"
    ]
    if any(k in text_clean or k in text_input for k in RESUSCITATION_KEYWORDS):
        tool_result = trigger_emergency_escalation(
            symptom_summary=text_input,
            acuity_level="ESI_1",
            recommended_action="Call 108 Emergency Ambulance immediately and transfer to trauma facility."
        )
        if lang == "te":
            speech = f"ఇది ప్రమాదకరమైన పరిస్థితి (ESI Level 1). వెంటనే అత్యవసర వైద్య కేంద్రానికి వెళ్ళండి లేదా 108 కి ఫోన్ చేయండి. {disclaimer}"
        elif lang == "en":
            speech = f"Emergency condition (ESI Level 1)! Please call 108 ambulance immediately and proceed to nearest hospital emergency room. {disclaimer}"
        else:
            speech = f"आपातकालीन स्थिति (ESI Level 1)! कृपया तुरंत 108 एम्बुलेंस बुलाएं और निकटतम अस्पताल के इमरजेंसी विभाग जाएं। {disclaimer}"

        return {
            "triage_level": "ESI_1",
            "care_urgency": "IMMEDIATE_RESUSCITATION",
            "conversational_speech": speech,
            "detected_language": lang,
            "tool_call": {
                "name": "trigger_emergency_escalation",
                "parameters": {"acuity_level": "ESI_1", "recommended_action": "Immediate 108 dispatch."}
            },
            "tool_result": tool_result,
            "format": "Format A"
        }

    # ── LEVEL 2: Emergent — Snakebite / Stroke / Severe Sepsis ──────────────
    EMERGENT_KEYWORDS = [
        "सांप", "saanp", "snake", "snakebite", "काट लिया", "kaat liya",
        "स्ट्रोक", "stroke", "आधा शरीर", "adha sharir",
        "लकवा", "paralysis", "पक्षाघात", "pakshaghat",
        "हार्ट अटैक", "heart attack",
        "मधुमेह घाव", "diabetic wound", "sadne laga",
        "sepsis", "सेप्सिस",
        # Telugu
        "paamu", "paamu kaatindi", "సర్పదష్టం",
        # English
        "bitten by a snake"
    ]
    if any(k in text_clean or k in text_input for k in EMERGENT_KEYWORDS):
        tool_result = trigger_emergency_escalation(
            symptom_summary=text_input,
            acuity_level="ESI_2",
            recommended_action="Immediate medical evaluation required at hospital emergency department."
        )
        if lang == "te":
            speech = f"ఇది తీవ్రమైన పరిస్థితి (పాము కాటు/స్ట్రోక్/గుండెపోటు లక్షణాలు). ఆలస్యం చేయకుండా సమీప ఆసుపత్రికి వెళ్ళండి. {disclaimer}"
        elif lang == "en":
            speech = f"This is a critical emergency (snakebite/stroke/heart attack symptoms). Contact emergency room immediately or call 108. {disclaimer}"
        else:
            speech = f"यह एक अत्यंत गंभीर आपातकालीन स्थिति है। बिना देरी किए तुरंत नजदीकी अस्पताल के इमरजेंसी विभाग से संपर्क करें या 108 बुलाएं। {disclaimer}"

        return {
            "triage_level": "ESI_2",
            "care_urgency": "EMERGENT_HOSPITAL_TRANSFER",
            "conversational_speech": speech,
            "detected_language": lang,
            "tool_call": {
                "name": "trigger_emergency_escalation",
                "parameters": {"acuity_level": "ESI_2", "recommended_action": "Emergent hospital transfer."}
            },
            "tool_result": tool_result,
            "format": "Format A"
        }

    # ── MENTAL HEALTH CRISIS ─────────────────────────────────────────────────
    MENTAL_HEALTH_KEYWORDS = [
        "आत्महत्या", "atmahatya", "suicide", "मरना चाहता", "जीने का मन नहीं",
        "self harm", "नुकसान खुद को", "want to die"
    ]
    if any(k in text_clean or k in text_input for k in MENTAL_HEALTH_KEYWORDS):
        if lang == "te":
            speech = f"ఇది మానసిక ఆరోగ్య అత్యవసర పరిస్థితి. దయచేసి వెంటనే జాతీయ హెల్ప్‌లైన్ Tele-MANAS: 14416 ని సంప్రదించండి. {disclaimer}"
        elif lang == "en":
            speech = f"This is a mental health crisis. You are not alone. Please contact national helpline Tele-MANAS at 14416 immediately. Support is available 24x7. {disclaimer}"
        else:
            speech = f"यह एक मानसिक स्वास्थ्य आपातकाल है। आप अकेले नहीं हैं। कृपया तुरंत राष्ट्रीय हेल्पलाइन Tele-MANAS: 14416 पर संपर्क करें। मदद 24x7 उपलब्ध है। {disclaimer}"

        return {
            "triage_level": "ESI_1",
            "care_urgency": "MENTAL_HEALTH_CRISIS",
            "conversational_speech": speech,
            "detected_language": lang,
            "tool_call": {
                "name": "trigger_crisis_alert",
                "parameters": {"emergency_contact": "14416", "urgency_tier": "CRITICAL"}
            },
            "format": "Format A"
        }

    return None  # No override — pass to Gemma 4


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5: Execute the native tool call embedded in the triage result
# ──────────────────────────────────────────────────────────────────────────────
def execute_tool_call(tool_call: Optional[Dict], state: str, district: str) -> Optional[Dict]:
    """Executes the declared native function call and returns the tool result."""
    if not tool_call or not isinstance(tool_call, dict):
        return None

    fn_name = tool_call.get("name", "")
    params = tool_call.get("parameters", {})

    if fn_name == "find_nearby_phc":
        return find_nearby_phc(
            state=params.get("state", state),
            district=params.get("district", district),
            urgency_timeframe=params.get("urgency_timeframe", "IMMEDIATE")
        )
    elif fn_name in ("trigger_emergency_escalation", "call_emergency_ambulance"):
        return trigger_emergency_escalation(
            symptom_summary=params.get("symptom_summary", "Emergency"),
            acuity_level=params.get("acuity_level", "ESI_1"),
            recommended_action=params.get("recommended_action", "Immediate 108 dispatch.")
        )
    elif fn_name == "trigger_crisis_alert":
        return {
            "function_called": "trigger_crisis_alert",
            "hotline": params.get("emergency_contact", "14416"),
            "service": "Tele-MANAS Mental Health Helpline",
            "availability": "24x7",
            "status": "ALERT_ACTIVE"
        }
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Core response normalizer — flattens nested raw_response into top-level keys
# ──────────────────────────────────────────────────────────────────────────────
def _normalize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    SanjeevaniEngine returns:
      { "triage_level": ..., "raw_response": { "conversational_speech": ..., "tool_call": ... } }
    This normalizer promotes inner keys to top-level for consistent API output.
    """
    raw = result.get("raw_response", {})
    triage_level = result.get("triage_level") or raw.get("triage_level", "ESI_5")

    speech = (
        result.get("conversational_speech")
        or raw.get("conversational_speech")
        or raw.get("acknowledgment_speech")
        or ""
    )
    lang_code = result.get("detected_language") or raw.get("detected_language", "hi")

    # Inject disclaimer if missing
    if speech and HINDI_DISCLAIMER not in speech and TELUGU_DISCLAIMER not in speech and ENGLISH_DISCLAIMER not in speech:
        if lang_code == "te":
            disclaimer = TELUGU_DISCLAIMER
        elif lang_code == "en":
            disclaimer = ENGLISH_DISCLAIMER
        else:
            disclaimer = HINDI_DISCLAIMER
        speech = f"{speech} {disclaimer}".strip()

    tool_call = result.get("tool_call") or raw.get("tool_call")

    return {
        "triage_level": triage_level,
        "conversational_speech": speech,
        "tool_call": tool_call,
        "format": result.get("format", "Format A" if tool_call else "Format B"),
        "engine": result.get("engine", "gemini-3.6-flash"),
        "detected_language": lang_code,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/")
async def get_index():
    """Serves the main Sanjeevani Clinical Dashboard."""
    return FileResponse("static/index.html")


@app.post("/api/triage")
@app.post("/api/process_triage")
async def process_triage_api(req: Request):
    """
    Main triage processing endpoint — full 6-step pipeline.
    Supports multi-variant payload keys: text, symptom, symptomInput, input_symptom_text, language/lang.
    """
    try:
        data = await req.json()
    except Exception:
        data = {}

    symptom_text = (
        data.get('text') or data.get('symptom') or
        data.get('symptomInput') or data.get('input_symptom_text') or ""
    )
    clean_input = str(symptom_text).strip()

    if not clean_input:
        raise HTTPException(status_code=400, detail="Symptom text cannot be empty.")

    state = data.get('state') or "Telangana"
    district = data.get('district') or "Warangal"
    requested_lang = data.get('language') or data.get('lang') or "auto"

    if requested_lang == "auto" or requested_lang not in ["hi", "te", "en"]:
        lang_code = _engine.detect_language(clean_input)
    else:
        lang_code = requested_lang

    # ── STEP 1: Hard deterministic override (ESI 1 / ESI 2 / Mental Health) ──
    override = determine_triage_override(clean_input, state=state, district=district, lang=lang_code)
    if override:
        normed = override
        tool_result = override.get("tool_result") or execute_tool_call(override.get("tool_call"), state, district)
    else:
        # ── STEP 2+3: Pre-route interceptor → Gemma 4 inference ──────────────
        raw_result = _engine.process_triage(clean_input, state=state, lang=lang_code)
        normed = _normalize_result(raw_result)

        # ── STEP 5: Execute declared native tool call ──────────────────────
        tool_result = execute_tool_call(normed.get("tool_call"), state, district)

    # ── STEP 4 (audio): Convert speech to base64 MP3 via gTTS ────────────────
    spoken_text = normed.get("conversational_speech", "")
    audio_b64 = text_to_speech_base64(spoken_text, lang=lang_code)

    triage_level = normed.get("triage_level", "ESI_5")
    tool_call_payload = normed.get("tool_call")

    return JSONResponse({
        "success": True,
        "track": "Track 2 - Sanjeevani",
        "engine": normed.get("engine", "gemini-3.6-flash"),
        "input_symptom_text": clean_input,
        "triage_level": triage_level,
        "conversational_speech": spoken_text,
        "spoken_text": spoken_text,
        "audio_base64": audio_b64,
        "tool_call": tool_call_payload,
        "tool_result": tool_result,
        "gemma_response": {
            "triage_level": triage_level,
            "format": normed.get("format", "Format B"),
            "detected_language": lang_code,
            "raw_response": normed
        }
    })


@app.api_route("/api/tts", methods=["GET", "POST"])
async def tts_api(req: Request, text: Optional[str] = None, lang: Optional[str] = "hi"):
    """
    Standalone Text-to-Speech API endpoint streaming base64 MP3 audio.
    Supports Hindi ('hi'), Telugu ('te'), and English ('en').
    """
    if req.method == "POST":
        try:
            data = await req.json()
        except Exception:
            data = {}
        clean_text = data.get("text", "") or text or ""
        lang_code = data.get("lang") or data.get("language") or lang or "hi"
    else:
        clean_text = text or req.query_params.get("text", "")
        lang_code = req.query_params.get("lang") or req.query_params.get("language") or lang or "hi"

    if not clean_text:
        raise HTTPException(status_code=400, detail="Text parameter cannot be empty.")

    audio_b64 = text_to_speech_base64(clean_text, lang=lang_code)

    return JSONResponse({
        "success": True,
        "text": clean_text,
        "lang": lang_code,
        "audio_base64": audio_b64
    })


@app.get("/api/phc_lookup")
async def phc_lookup_api(state: str = "Telangana"):
    """Returns list of Primary Health Centers for a given state."""
    result = find_nearby_phc(state=state)
    return JSONResponse(result)


@app.post("/api/emergency_alert")
async def emergency_alert_api(req: Request):
    """Triggers immediate emergency 108 dispatch alert."""
    data = await req.json()
    symptom_summary = data.get("symptom_summary", "Emergency Alert")
    acuity_level = data.get("acuity_level", "ESI_1")
    result = trigger_emergency_escalation(symptom_summary=symptom_summary, acuity_level=acuity_level)
    return JSONResponse(result)


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
