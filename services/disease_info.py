from __future__ import annotations


DEFAULT_INFO = {
    "en": {
        "description": "The model detected this plant or disease class. Use field inspection to confirm symptoms before treatment.",
        "treatment": "Isolate affected leaves if symptoms are visible, remove severely infected material, and consult local agricultural guidance for crop-specific treatment.",
    },
    "hi": {
        "description": "मॉडल ने इस पौधे या रोग वर्ग की पहचान की है। उपचार से पहले खेत में लक्षणों की पुष्टि करें।",
        "treatment": "लक्षण दिखने पर प्रभावित पत्तियों को अलग करें, अधिक संक्रमित भाग हटाएं और फसल-विशेष उपचार के लिए स्थानीय कृषि सलाह लें।",
    },
    "te": {
        "description": "మోడల్ ఈ మొక్క లేదా వ్యాధి వర్గాన్ని గుర్తించింది. చికిత్సకు ముందు పొలంలో లక్షణాలను నిర్ధారించండి.",
        "treatment": "లక్షణాలు కనిపిస్తే ప్రభావిత ఆకులను వేరు చేయండి, తీవ్రంగా సంక్రమించిన భాగాలను తొలగించండి మరియు పంటకు అనుగుణమైన స్థానిక వ్యవసాయ సలహా తీసుకోండి.",
    },
}


DISEASE_LIBRARY = {
    "Apple Scab": {
        "en": {
            "description": "A fungal disease that causes dark, scabby lesions on leaves and fruit.",
            "treatment": "Remove infected leaves, improve airflow, avoid overhead watering, and apply a recommended fungicide when needed.",
        },
        "hi": {
            "description": "यह फफूंद जनित रोग है जिससे पत्तियों और फलों पर काले, खुरदरे धब्बे बनते हैं।",
            "treatment": "संक्रमित पत्तियां हटाएं, हवा का प्रवाह बढ़ाएं, ऊपर से पानी देने से बचें और जरूरत पड़ने पर अनुशंसित फफूंदनाशक लगाएं।",
        },
        "te": {
            "description": "ఇది ఆకులు మరియు పండ్లపై నల్లటి గరుకైన మచ్చలు కలిగించే ఫంగస్ వ్యాధి.",
            "treatment": "సంక్రమిత ఆకులను తొలగించండి, గాలి ప్రసరణను మెరుగుపరచండి, పై నుంచి నీరు పోయడం తగ్గించండి మరియు అవసరమైతే సిఫారసు చేసిన ఫంగిసైడ్ వాడండి.",
        },
    },
    "Black Rot": {
        "en": {
            "description": "A fungal infection that can cause leaf spots, fruit rot, and cankers on apple trees.",
            "treatment": "Prune infected branches, remove fallen debris, sanitize tools, and use protective fungicide during risk periods.",
        },
        "hi": {
            "description": "यह फफूंद संक्रमण है जो सेब में पत्ती धब्बे, फल सड़न और शाखा कैंकर पैदा कर सकता है।",
            "treatment": "संक्रमित शाखाएं काटें, गिरे हुए अवशेष हटाएं, औजार साफ रखें और जोखिम अवधि में सुरक्षात्मक फफूंदनाशक इस्तेमाल करें।",
        },
        "te": {
            "description": "ఇది ఆపిల్ చెట్లలో ఆకు మచ్చలు, పండు కుళ్లు మరియు కొమ్మల కాంకర్ కలిగించే ఫంగస్ సంక్రమణ.",
            "treatment": "సంక్రమిత కొమ్మలను కత్తిరించండి, పడిపోయిన చెత్తను తొలగించండి, పరికరాలను శుభ్రంగా ఉంచండి మరియు ప్రమాద కాలంలో రక్షణ ఫంగిసైడ్ వాడండి.",
        },
    },
    "Cedar Apple Rust": {
        "en": {
            "description": "A fungal rust disease that produces orange leaf spots and spreads between apple and cedar hosts.",
            "treatment": "Remove nearby cedar galls when possible, prune infected leaves, and apply preventive fungicide early in the season.",
        },
        "hi": {
            "description": "यह रस्ट फफूंद रोग है जिससे नारंगी पत्ती धब्बे बनते हैं और यह सेब व सीडर पौधों के बीच फैलता है।",
            "treatment": "संभव हो तो पास के सीडर गॉल हटाएं, संक्रमित पत्तियां काटें और मौसम की शुरुआत में रोकथाम वाला फफूंदनाशक लगाएं।",
        },
        "te": {
            "description": "ఇది నారింజ రంగు ఆకు మచ్చలు కలిగించే రస్ట్ ఫంగస్ వ్యాధి; ఇది ఆపిల్ మరియు సీడర్ మొక్కల మధ్య వ్యాపిస్తుంది.",
            "treatment": "సాధ్యమైతే దగ్గరలోని సీడర్ గాల్స్ తొలగించండి, సంక్రమిత ఆకులను కత్తిరించండి మరియు సీజన్ ప్రారంభంలో నిరోధక ఫంగిసైడ్ వాడండి.",
        },
    },
    "Healthy": {
        "en": {
            "description": "The leaf appears healthy based on the current model prediction.",
            "treatment": "Continue regular monitoring, balanced watering, proper nutrition, and field sanitation.",
        },
        "hi": {
            "description": "मॉडल के वर्तमान अनुमान के अनुसार पत्ती स्वस्थ दिखाई देती है।",
            "treatment": "नियमित निगरानी, संतुलित सिंचाई, उचित पोषण और खेत की स्वच्छता बनाए रखें।",
        },
        "te": {
            "description": "ప్రస్తుత మోడల్ అంచనా ప్రకారం ఆకు ఆరోగ్యంగా కనిపిస్తోంది.",
            "treatment": "నియమితంగా గమనించండి, సమతుల్య నీరుపారుదల, సరైన పోషణ మరియు పొలం పరిశుభ్రత కొనసాగించండి.",
        },
    },
}


def clean_prediction_label(prediction_text: str) -> str:
    return prediction_text.replace("Predicted class:", "").strip()


def get_disease_info(label: str, language_code: str = "en") -> dict[str, str]:
    label = clean_prediction_label(label)
    localized = DISEASE_LIBRARY.get(label, DEFAULT_INFO)
    info = localized.get(language_code) or localized["en"]
    return {
        "label": label,
        "description": info["description"],
        "treatment": info["treatment"],
    }
