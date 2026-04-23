from __future__ import annotations


LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
}

LANGUAGE_LABELS = {
    "en": {
        "disease": "Disease detected",
        "description": "Description",
        "treatment": "Treatment",
        "weather": "Weather-aware advice",
        "humidity": "High humidity detected. Risk of fungal spread is high.",
        "temperature": "High temperature may stress the plant.",
        "normal": "Current weather does not add a major extra risk signal.",
    },
    "hi": {
        "disease": "पहचाना गया रोग",
        "description": "विवरण",
        "treatment": "उपचार",
        "weather": "मौसम आधारित सलाह",
        "humidity": "अधिक नमी मिली है। फंगल रोग फैलने का जोखिम बढ़ सकता है।",
        "temperature": "अधिक तापमान पौधे पर तनाव बढ़ा सकता है।",
        "normal": "वर्तमान मौसम से कोई बड़ा अतिरिक्त जोखिम संकेत नहीं दिख रहा है।",
    },
    "te": {
        "disease": "గుర్తించిన వ్యాధి",
        "description": "వివరణ",
        "treatment": "చికిత్స",
        "weather": "వాతావరణ ఆధారిత సలహా",
        "humidity": "అధిక తేమ ఉంది. ఫంగస్ వ్యాప్తి ప్రమాదం పెరగవచ్చు.",
        "temperature": "అధిక ఉష్ణోగ్రత మొక్కపై ఒత్తిడిని పెంచవచ్చు.",
        "normal": "ప్రస్తుత వాతావరణం పెద్ద అదనపు ప్రమాదాన్ని సూచించడం లేదు.",
    },
}


def language_code(language_name: str) -> str:
    return LANGUAGES.get(language_name, "en")


def weather_risk_text(weather: dict[str, object] | None, code: str) -> str:
    labels = LANGUAGE_LABELS.get(code, LANGUAGE_LABELS["en"])
    if not weather or not weather.get("available"):
        return ""

    messages = []
    humidity = weather.get("humidity")
    temperature = weather.get("temperature")
    if isinstance(humidity, (int, float)) and humidity > 70:
        messages.append(labels["humidity"])
    if isinstance(temperature, (int, float)) and temperature > 30:
        messages.append(labels["temperature"])
    if not messages:
        messages.append(labels["normal"])
    return " ".join(messages)


def build_advisory_text(
    disease_info: dict[str, str],
    weather: dict[str, object] | None,
    language_name: str,
) -> tuple[str, str]:
    code = language_code(language_name)
    labels = LANGUAGE_LABELS.get(code, LANGUAGE_LABELS["en"])
    risk_text = weather_risk_text(weather, code)

    lines = [
        f"{labels['disease']}: {disease_info['label']}.",
        f"{labels['description']}: {disease_info['description']}",
        f"{labels['treatment']}: {disease_info['treatment']}",
    ]
    if risk_text:
        lines.append(f"{labels['weather']}: {risk_text}")
    return "\n".join(lines), code
