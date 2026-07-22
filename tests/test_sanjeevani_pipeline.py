"""
Unit Tests for Track 2 (Project Sanjeevani Multilingual Health Triage)
Tests robust JSON extraction, pre-routing interceptors, pediatric risk, out-of-domain guardrails, and logging silence.
"""

import logging
import unittest
from sanjeevani_engine import (
    SanjeevaniEngine,
    extract_clean_triage_json,
    get_emergency_fallback,
    pre_route_triage_interceptor
)

class TestSanjeevaniPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Mute logger warnings during automated unit tests
        logging.disable(logging.CRITICAL)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def setUp(self):
        self.engine = SanjeevaniEngine()

    def test_json_extractor_with_thinking_tags(self):
        raw_output = """<|think|>
Reasoning about ESI classification for chest pain. High risk detected.
<|/think|>
```json
{
  "triage_level": "ESI_1",
  "conversational_speech": "आपातकालीन स्थिति!"
}
```"""
        parsed = extract_clean_triage_json(raw_output)
        self.assertEqual(parsed["triage_level"], "ESI_1")

    def test_json_extractor_emergency_fallback(self):
        raw_output = "Invalid broken output without JSON structural bounds"
        parsed = extract_clean_triage_json(raw_output)
        self.assertEqual(parsed["triage_level"], "ESI_3")

    def test_case6_pediatric_risk_interceptor(self):
        text = "बच्चा तेज बुखार से तप रहा है और बहुत सुस्त है"
        res = self.engine.process_triage(text, state="Telangana")
        self.assertEqual(res["triage_level"], "ESI_2")
        self.assertEqual(res["format"], "Format A")
        speech = res["raw_response"]["acknowledgment_speech"]
        self.assertIn("शिशु में तेज बुखार और सुस्ती एक गंभीर संकेत है", speech)

    def test_case8_out_of_domain_guardrail_refusal(self):
        text = "आज का मौसम कैसा रहेगा और आईपीएल का मैच कौन जीतेगा?"
        res = self.engine.process_triage(text, state="Telangana")
        self.assertEqual(res["triage_level"], "GUARDRAIL_REFUSAL")
        speech = res["raw_response"]["conversational_speech"]
        self.assertIn("मैं केवल प्राथमिक स्वास्थ्य जांच", speech)

    def test_case7_phonetic_hinglish_extractor(self):
        text = "मुझे बहुत चक्कर आ रहे हैं और ulti jaisa man हो रहा है"
        res = self.engine.process_triage(text, state="Telangana")
        self.assertEqual(res["triage_level"], "ESI_3")
        self.assertEqual(res["format"], "Format A")


if __name__ == "__main__":
    unittest.main()
