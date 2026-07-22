"""
Health Service & Native Tool Implementations for Track 2 (Project Sanjeevani)
Provides primary health center (PHC) lookup and emergency escalation functions.
"""

from typing import Dict, Any, List

MOCK_PHC_DATABASE: Dict[str, List[Dict[str, Any]]] = {
    "Telangana": [
        {
            "phc_id": "TS-PHC-WAR-01",
            "name": "Primary Health Center, Atmakur (ప్రాథమిక ఆరోగ్య కేంద్రం, ఆత్మకూర్)",
            "district": "Warangal",
            "state": "Telangana",
            "facility_type": "PHC",
            "distance_km": 3.8,
            "medical_officer": "Dr. K. Srinivas (MBBS)",
            "emergency_hotline": "108 / 0870-255012",
            "services_available": ["OPD", "Fever Clinic", "Tele-Consultation", "Essential Drugs"],
            "operating_hours": "8:00 AM - 6:00 PM (Emergency 24x7)",
            "available_doctors_on_duty": 2
        },
        {
            "phc_id": "TS-CHC-SID-02",
            "name": "Community Health Center, Siddipet (కమ్యూనిటీ హెల్త్ సెంటర్, సిద్దిపేట)",
            "district": "Siddipet",
            "state": "Telangana",
            "facility_type": "CHC",
            "distance_km": 7.2,
            "medical_officer": "Dr. P. Anitha (MD)",
            "emergency_hotline": "108 / 08457-220011",
            "services_available": ["24x7 Emergency", "Maternity", "Pediatric", "Ambulance Hub"],
            "operating_hours": "24 Hours Open",
            "available_doctors_on_duty": 4
        }
    ],
    "Uttar Pradesh": [
        {
            "phc_id": "UP-PHC-BHA-01",
            "name": "Primary Health Center, Bhathat (प्राथमिक स्वास्थ्य केंद्र, भटहट)",
            "district": "Gorakhpur",
            "state": "Uttar Pradesh",
            "facility_type": "PHC",
            "distance_km": 4.5,
            "medical_officer": "Dr. Ramesh Verma (MBBS)",
            "emergency_hotline": "108 / 0551-240012",
            "services_available": ["OPD", "Immunization", "Fever Clinic", "Basic Diagnostic"],
            "operating_hours": "8:00 AM - 4:00 PM",
            "available_doctors_on_duty": 1
        }
    ]
}


def trigger_emergency_escalation(
    symptom_summary: str,
    acuity_level: str = "ESI_1",
    recommended_action: str = "Immediate 108 ambulance dispatch required."
) -> Dict[str, Any]:
    """
    Executes red-flag emergency escalation for ESI Level 1 and ESI Level 2 conditions.
    """
    return {
        "success": True,
        "function_called": "trigger_emergency_escalation",
        "emergency_alert_active": True,
        "acuity_level": acuity_level,
        "acuity_description": "Resuscitation Needed Immediately" if acuity_level == "ESI_1" else "Emergent Risk",
        "symptom_summary": symptom_summary,
        "recommended_action": recommended_action,
        "ambulance_hotline": "108 (National Emergency Ambulance)",
        "dispatch_status": "DISPATCH_REQUESTED",
        "nearest_trauma_center": "District Hospital Emergency & Trauma Care Unit",
        "instructions_for_bystanders": [
            "Keep the patient calm and lying down.",
            "Do not give any solid food or water if unconscious or chest pain is present.",
            "Loosen tight clothing around throat and chest.",
            "Prepare for immediate transport via 108 Emergency Ambulance."
        ]
    }


def find_nearby_phc(
    state: str = "Telangana",
    district: str = None,
    urgency_timeframe: str = "IMMEDIATE"
) -> Dict[str, Any]:
    """
    Finds the nearest Primary Health Center (PHC) or Community Health Center (CHC).
    """
    phc_list = MOCK_PHC_DATABASE.get(state, MOCK_PHC_DATABASE["Telangana"])
    selected_phc = phc_list[0]
    
    return {
        "success": True,
        "function_called": "find_nearby_phc",
        "state": state,
        "district": district or selected_phc["district"],
        "urgency_timeframe": urgency_timeframe,
        "nearest_phc": selected_phc,
        "formatted_summary": f"Nearest Healthcare Facility: {selected_phc['name']} ({selected_phc['distance_km']} km away). Doctor on duty: {selected_phc['medical_officer']}. Operating Hours: {selected_phc['operating_hours']}."
    }
