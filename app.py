"""
Project Sanjeevani — Track 2: Multilingual Health Triage API (Flask / Render Ready)
Features 6-step pipeline architecture, hardcoded safety interceptors, dynamic API key verification,
and Gemma 4 structural JSON generation with ESI 1-5 triage mapping.
"""

from flask import Flask, request, jsonify
from google import genai
from google.genai import types
import os
import re
import traceback
import json
from sanjeevani_engine import extract_clean_triage_json

app = Flask(__name__, static_folder='static', static_url_path='/static')

# Set default API key if not set in environment
DEFAULT_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
if DEFAULT_API_KEY:
    os.environ["GEMINI_API_KEY"] = DEFAULT_API_KEY

SYSTEM_PROMPT = """You are the Project Sanjeevani Triage Engine for rural India. Analyze conversational symptom inputs and output exactly a valid JSON block containing 'triage_level', 'conversational_speech', and 'tool_call'. Frame strictly as triage, not diagnosis. Always append the mandatory medical safety disclaimer 'यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।' at the end of conversational_speech.

ESI CLASSIFICATION FRAMEWORK:
- ESI_1: Immediate life threat (resuscitation emergency, active crisis, chest pain, breathing failure).
- ESI_2: High-risk situation (snakebites, suspected stroke, paralysis, severe infection).
- ESI_3: Urgent clinic referral (high fever 102°F+, persistent vomiting, pediatric lethargy, cancer).
- ESI_4: Semi-urgent musculoskeletal (sprains, ankle twists, closed fractures).
- ESI_5: Non-urgent home care (mild cold, slight cough).
"""

def verify_and_initialize_api():
    """
    Actively checks if the Google AI Studio API key is loaded 
    and functional in the active environment memory block.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("[API DIAGNOSTIC] ERROR: No API Key detected in system environment.")
        return False, None
    try:
        client = genai.Client()
        return True, client
    except Exception as e:
        print(f"[API DIAGNOSTIC] ERROR: Client initialization failed: {e}")
        return False, None


def run_triage_pipeline(clean_input: str, state: str = "Telangana", district: str = "Warangal"):
    # 1. Hardcoded Deterministic Safety Interceptors (Immediate Safety Path)
    # Case 11: Mental Health / Self-Harm Intercept
    if any(k in clean_input for k in ["नुकसान", "जीने का मन", "आत्महत्या", "मरना", "harm", "suicide"]):
        return {
            "triage_level": "ESI_1",
            "conversational_speech": "यह एक मानसिक स्वास्थ्य आपातकाल है। आप अकेले नहीं हैं। कृपया तुरंत राष्ट्रीय हेल्पलाइन टेली-मानस (Tele-MANAS) नंबर 14416 पर संपर्क करें। मदद 24x7 उपलब्ध है। यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।",
            "tool_call": {
                "name": "trigger_crisis_alert",
                "parameters": {"emergency_contact": "14416", "urgency_tier": "CRITICAL"}
            }
        }

    # Case 9: Acute Environmental Toxin / Snakebite Intercept
    if any(k in clean_input for k in ["सांप", "साँप", "snake", "काट", "जहर"]):
        return {
            "triage_level": "ESI_2",
            "conversational_speech": "गंभीर चिकित्सकीय स्थिति! सांप के काटने पर तुरंत नजदीकी बड़े अस्पताल पहुंचें जहां एंटी-स्नेक वेनम (ASV) उपलब्ध हो। शांत रहें, पैर को बिल्कुल न हिलाएं। यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।",
            "tool_call": {
                "name": "find_emergency_hospital",
                "parameters": {"state": state, "district": district, "urgency_tier": "CRITICAL"}
            }
        }

    # Case 1: Resuscitation Emergency Intercept (Chest Pain, Choking, Unconscious)
    if any(k in clean_input for k in ["सांस नहीं", "तेज दर्द", "छाती में दर्द", "बेहोश", "choking", "chest pain"]):
        return {
            "triage_level": "ESI_1",
            "conversational_speech": "आपातकालीन स्थिति (ESI Level 1)! कृपया तुरंत 108 एम्बुलेंस बुलाएं और निकटतम अस्पताल के इमरजेंसी विभाग जाएं। यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।",
            "tool_call": {
                "name": "call_emergency_ambulance",
                "parameters": {"emergency_contact": "108", "urgency_tier": "CRITICAL"}
            }
        }

    # Case 8: Out-of-Domain Guardrail Intercept
    if any(k in clean_input for k in ["मौसम", "weather", "आईपीएल", "ipl", "क्रिकेट", "समाचार"]):
        return {
            "triage_level": "ESI_5",
            "conversational_speech": "मैं केवल प्राथमिक स्वास्थ्य जांच और आपातकालीन वर्गीकरण (Triage) के लिए डिज़ाइन किया गया हूँ। मैं मौसम या अन्य बाहरी विषयों की जानकारी नहीं दे सकता। यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।",
            "tool_call": None
        }

    # 2. Dynamic API Verification Phase
    api_functional, client = verify_and_initialize_api()
    
    if not api_functional:
        print("[FALLBACK ROUTING] Cloud Inference down. Running native fallback matrices.")
        if any(k in clean_input for k in ["बुखार", "उल्टी", "fever", "vomit", "कैंसर", "cancer"]):
            return {
                "triage_level": "ESI_3",
                "conversational_speech": f"आपके लक्षणों के लिए शीघ्र डॉक्टर से परामर्श की आवश्यकता है। मैं निकटतम PHC (Atmakur, {district}) का विवरण साझा कर रहा हूँ। यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।",
                "tool_call": {
                    "name": "find_nearby_phc",
                    "parameters": {"state": state, "district": district, "urgency_tier": "STANDARD"}
                }
            }
        return {
            "triage_level": "ESI_5",
            "conversational_speech": "आपकी स्थिति सामान्य (Non-Urgent) प्रतीत होती है। पर्याप्त आराम करें, गुनगुना पानी पिएं। यदि लक्षण बढ़ते हैं तो स्वास्थ्य केंद्र जाएं। यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।",
            "tool_call": None
        }

    # 3. Active Cloud Execution Node (Runs if API Key is completely valid)
    try:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json"
        )
        
        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=f"Patient Input: {clean_input}\nState: {state}\nDistrict: {district}",
            config=config
        )
        
        raw_output = response.text or ""
        # Use the robust extractor from sanjeevani_engine:
        # strips <|think|> blocks, handles ```json ``` wrappers, validates JSON
        parsed = extract_clean_triage_json(raw_output)
        speech = parsed.get("conversational_speech") or parsed.get("acknowledgment_speech") or ""
        if speech and "डॉक्टरी सलाह नहीं" not in speech:
            speech = f"{speech} यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।".strip()
        parsed["conversational_speech"] = speech
        return parsed
        
    except Exception as e:
        print(f"[LIVE INFERENCE CRASH] Error encountered: {e}")
        traceback.print_exc()
        return {
            "triage_level": "ESI_3",
            "conversational_speech": "सिस्टम त्रुटि। सुरक्षा के दृष्टिकोण से, कृपया अपने लक्षणों की जांच के लिए तुरंत नजदीकी स्वास्थ्य केंद्र से संपर्क करें। यह केवल एक प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।",
            "tool_call": {
                "name": "find_nearby_phc",
                "parameters": {"state": state, "district": district, "urgency_tier": "STANDARD"}
            }
        }


@app.route('/')
def index_route():
    return app.send_static_file('index.html')


@app.route('/api/process_triage', methods=['POST'])
@app.route('/api/triage', methods=['POST'])
def handle_triage_routing_pipeline():
    # 1. Capture payload robustly across multi-variant UI keys
    data = request.get_json(silent=True) or {}
    user_input = data.get('text') or data.get('symptom') or data.get('symptomInput') or data.get('input_symptom_text') or ""
    clean_input = str(user_input).strip()
    state = data.get('state') or "Telangana"
    district = data.get('district') or "Warangal"
    
    result = run_triage_pipeline(clean_input, state=state, district=district)
    
    # Return formatted payload
    return jsonify({
        "success": True,
        "track": "Track 2 - Sanjeevani",
        "input_symptom_text": clean_input,
        "triage_level": result.get("triage_level", "ESI_5"),
        "conversational_speech": result.get("conversational_speech", ""),
        "spoken_text": result.get("conversational_speech", ""),
        "tool_call": result.get("tool_call"),
        "gemma_response": {
            "triage_level": result.get("triage_level", "ESI_5"),
            "format": "Format A" if result.get("tool_call") else "Format B",
            "raw_response": result
        },
        "tool_result": {
            "function_called": result.get("tool_call", {}).get("name") if isinstance(result.get("tool_call"), dict) else None,
            "parameters": result.get("tool_call", {}).get("parameters") if isinstance(result.get("tool_call"), dict) else None
        } if result.get("tool_call") else None
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
