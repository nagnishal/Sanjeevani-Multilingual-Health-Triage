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

from sanjeevani_engine import SanjeevaniEngine, pre_route_triage_interceptor, extract_clean_triage_json, HINDI_DISCLAIMER, TELUGU_DISCLAIMER
from health_service import trigger_emergency_escalation, find_nearby_phc
from speech_service import text_to_speech_base64

logger = logging.getLogger("sanjeevani.server")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Project Sanjeevani — Track 2 Multilingual Health Triage API",
    description="Build with Gemma 4 Hackathon — Multilingual Primary Healthcare Triage & PHC Routing",
    version="2.1.0"
)

# Shared engine instance (avoids re-instantiating client on each request)
_engine = SanjeevaniEngine(model_name="gemini-3.6-flash")

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: Expanded deterministic safety router (ESI 1 / ESI 2 hard intercepts)
# Implements the explicit clinical safety boundary requested by user.
# ──────────────────────────────────────────────────────────────────────────────
def determine_triage_override(text_input: str, state: str = "Telangana", district: str = "Warangal") -> Optional[Dict[str, Any]]:
    """
    Deterministic pre-filter for absolute life-threatening emergencies.
    Runs BEFORE the Gemma 4 model call to guarantee correct routing for
    ESI 1 (Resuscitation) and ESI 2 (Emergent) conditions.
    Returns a fully structured API response dict, or None to pass through.
    """
    text_clean = text_input.lower()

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
    ]
    if any(k in text_clean or k in text_input for k in RESUSCITATION_KEYWORDS):
        tool_result = trigger_emergency_escalation(
            symptom_summary=text_input,
            acuity_level="ESI_1",
            recommended_action="Call 108 Emergency Ambulance immediately and transfer to trauma facility."
        )
        return {
            "triage_level": "ESI_1",
            "care_urgency": "IMMEDIATE_RESUSCITATION",
            "conversational_speech": (
                "आपातकालीन स्थिति (ESI Level 1)! कृपया तुरंत 108 एम्बुलेंस बुलाएं और निकटतम "
                "अस्पताल के इमरजेंसी विभाग जाएं। " + HINDI_DISCLAIMER
            ),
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
        "हार్ट अटैक", "heart attack",
        "मधुमेह घाव", "diabetic wound", "썩어", "sadne laga",
        "sepsis", "सेप्सिस",
        # Telugu
        "paamu", "paamu kaatindi", "సర్పదష్టం",
    ]
    if any(k in text_clean or k in text_input for k in EMERGENT_KEYWORDS):
        tool_result = trigger_emergency_escalation(
            symptom_summary=text_input,
            acuity_level="ESI_2",
            recommended_action="Immediate medical evaluation required at hospital emergency department."
        )
        return {
            "triage_level": "ESI_2",
            "care_urgency": "EMERGENT_HOSPITAL_TRANSFER",
            "conversational_speech": (
                "यह एक अत्यंत गंभीर आपातकालीन स्थिति है। बिना देरी किए तुरंत नजदीकी अस्पताल "
                "के इमरजेंसी विभाग से संपर्क करें या 108 बुलाएं। " + HINDI_DISCLAIMER
            ),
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
        "self harm", "नुकसान खुद को",
    ]
    if any(k in text_clean or k in text_input for k in MENTAL_HEALTH_KEYWORDS):
        return {
            "triage_level": "ESI_1",
            "care_urgency": "MENTAL_HEALTH_CRISIS",
            "conversational_speech": (
                "यह एक मानसिक स्वास्थ्य आपातकाल है। आप अकेले नहीं हैं। कृपया तुरंत "
                "राष्ट्रीय हेल्पलाइन Tele-MANAS: 14416 पर संपर्क करें। मदद 24x7 उपलब्ध है। "
                + HINDI_DISCLAIMER
            ),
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

    # conversational_speech can live at top-level OR inside raw_response
    speech = (
        result.get("conversational_speech")
        or raw.get("conversational_speech")
        or raw.get("acknowledgment_speech")
        or ""
    )

    # Inject disclaimer if missing
    if speech and HINDI_DISCLAIMER not in speech and TELUGU_DISCLAIMER not in speech:
        speech = f"{speech} {HINDI_DISCLAIMER}".strip()

    tool_call = result.get("tool_call") or raw.get("tool_call")

    return {
        "triage_level": triage_level,
        "conversational_speech": speech,
        "tool_call": tool_call,
        "format": result.get("format", "Format A" if tool_call else "Format B"),
        "engine": result.get("engine", "gemini-3.6-flash"),
        "detected_language": result.get("detected_language", "hi"),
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
    Supports multi-variant payload keys: text, symptom, symptomInput, input_symptom_text.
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

    # ── STEP 1: Hard deterministic override (ESI 1 / ESI 2 / Mental Health) ──
    override = determine_triage_override(clean_input, state=state, district=district)
    if override:
        normed = override
        # tool_result may already be embedded from determine_triage_override
        tool_result = override.get("tool_result") or execute_tool_call(override.get("tool_call"), state, district)
    else:
        # ── STEP 2+3: Pre-route interceptor → Gemma 4 inference ──────────────
        raw_result = _engine.process_triage(clean_input, state=state)
        normed = _normalize_result(raw_result)

        # ── STEP 5: Execute declared native tool call ──────────────────────
        tool_result = execute_tool_call(normed.get("tool_call"), state, district)

    # ── STEP 4 (audio): Convert speech to base64 MP3 via gTTS ────────────────
    spoken_text = normed.get("conversational_speech", "")
    lang_code = normed.get("detected_language", "hi")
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
            "raw_response": normed
        }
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
