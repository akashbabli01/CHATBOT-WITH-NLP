from flask import Flask, request, jsonify, render_template
import random
import re
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

app = Flask(__name__)

# ══════════════════════════════════════════════════════════
#  WEATHER API CONFIG  (WeatherAPI.com)
# ══════════════════════════════════════════════════════════
WEATHER_API_KEY = "0c4ea6b229c847849c9164507261904"
WEATHER_URL     = "http://api.weatherapi.com/v1/current.json"

# ══════════════════════════════════════════════════════════
#  AGRICULTURE INTENT DATASET
# ══════════════════════════════════════════════════════════
intents = [
    {
        "tag": "greeting",
        "patterns": [
            "hi", "hello", "hey", "good morning", "good evening",
            "what's up", "howdy", "greetings", "sup", "yo", "good afternoon"
        ],
        "responses": [
            "Hello, Farmer! 🌾 Ask me about crops, soil, fertilizers, or weather!",
            "Hey there! 🌱 I'm AgroBot — your smart farming assistant. How can I help?",
            "Hi! Welcome to AgroBot 🌿 Try asking: 'best crop for summer' or 'weather in Delhi'."
        ]
    },
    {
        "tag": "goodbye",
        "patterns": [
            "bye", "goodbye", "see you", "take care", "later",
            "exit", "quit", "farewell", "good night", "cya"
        ],
        "responses": [
            "Goodbye, happy farming! 🌾👋",
            "Take care! May your harvest be plentiful. 🌻",
            "Farewell! Come back anytime for farming advice. 🤖🌱"
        ]
    },
    {
        "tag": "thanks",
        "patterns": [
            "thanks", "thank you", "appreciate it", "many thanks",
            "cheers", "thx", "ty", "thank u", "thanks a lot"
        ],
        "responses": [
            "You're welcome! Happy farming! 😄🌾",
            "Anytime! I'm here to help you grow better crops. 🌿",
            "No problem! Feel free to ask more farming questions. 🚜"
        ]
    },
    {
        "tag": "crop_summer",
        "patterns": [
            "what crop is best in summer", "best crop for summer",
            "which crops grow in summer", "summer crops", "crops for hot weather",
            "what to grow in summer", "kharif crops", "summer farming"
        ],
        "responses": [
            "🌞 Best crops for summer (Kharif season):\n• Rice — thrives in warm, wet conditions\n• Maize — grows well in hot climates\n• Cotton — loves sunshine and heat\n• Groundnut — excellent summer crop\n• Soybean — great protein-rich summer crop\n\nTip: Ensure good irrigation during peak heat! 💧",
            "🌾 Top summer crops:\n• Paddy/Rice\n• Bajra (Pearl Millet)\n• Jowar (Sorghum)\n• Cotton\n• Sugarcane\n\nThese thrive in India's Kharif season (June–October). ☀️"
        ]
    },
    {
        "tag": "crop_winter",
        "patterns": [
            "best crop for winter", "what crop grows in winter",
            "winter crops", "rabi crops", "crops for cold weather",
            "what to grow in winter", "winter farming", "cold season crops"
        ],
        "responses": [
            "❄️ Best crops for winter (Rabi season):\n• Wheat — the most popular winter crop\n• Barley — cold-hardy and nutritious\n• Mustard — excellent oilseed for winter\n• Peas — frost-tolerant legume\n• Chickpea (Chana) — protein-rich winter crop\n\nTip: Sow Rabi crops after October monsoon retreat. 🌿",
            "🌾 Top Rabi (winter) crops:\n• Wheat\n• Oats\n• Linseed\n• Potato\n• Onion\n\nWinter crops are sown in Oct–Nov and harvested in Mar–Apr. ❄️🌱"
        ]
    },
    {
        "tag": "grow_rice",
        "patterns": [
            "how to grow rice", "rice farming", "rice cultivation",
            "paddy farming", "how to cultivate rice", "steps to grow rice",
            "rice planting guide", "grow paddy"
        ],
        "responses": [
            "🌾 How to Grow Rice:\n1. **Land Prep** — Plow and puddle the field\n2. **Seed Selection** — Use certified seeds (IR-64, Sona Masuri)\n3. **Nursery** — Raise seedlings for 20–25 days\n4. **Transplanting** — Plant seedlings 20×15 cm apart\n5. **Irrigation** — Keep 5–10 cm standing water\n6. **Fertilizer** — Apply NPK at recommended doses\n7. **Harvest** — Ready in 100–150 days\n\n💡 Tip: Proper water management boosts rice yield by 30%!",
        ]
    },
    {
        "tag": "grow_wheat",
        "patterns": [
            "how to grow wheat", "wheat farming", "wheat cultivation",
            "how to cultivate wheat", "steps to grow wheat",
            "wheat planting guide", "grow wheat crop"
        ],
        "responses": [
            "🌾 How to Grow Wheat:\n1. **Soil** — Well-drained loamy soil, pH 6–7.5\n2. **Sowing Time** — Mid-October to mid-November\n3. **Seed Rate** — 100 kg/hectare\n4. **Spacing** — Row spacing of 22.5 cm\n5. **Irrigation** — 4–6 irrigations (Crown Root, Tillering, Jointing, Flowering, Milking, Dough stages)\n6. **Fertilizer** — 120 kg N, 60 kg P, 40 kg K per hectare\n7. **Harvest** — 120–150 days after sowing\n\n💡 Tip: Avoid late sowing — it reduces yield significantly!",
        ]
    },
    {
        "tag": "fertilizer_wheat",
        "patterns": [
            "fertilizer for wheat", "best fertilizer for wheat",
            "which fertilizer for wheat", "manure for wheat",
            "wheat fertilizer recommendation", "fertilizer dose wheat"
        ],
        "responses": [
            "🌿 Fertilizer Guide for Wheat:\n• **Nitrogen (N):** 120 kg/ha — apply in 2–3 splits\n• **Phosphorus (P):** 60 kg/ha — apply at sowing\n• **Potassium (K):** 40 kg/ha — apply at sowing\n• **Zinc Sulfate:** 25 kg/ha if zinc-deficient soil\n• **Organic Manure:** 10–15 tons FYM/ha before sowing\n\n💡 Use Urea for nitrogen, DAP for phosphorus. Apply first N dose at sowing, rest at tillering.",
        ]
    },
    {
        "tag": "fertilizer_rice",
        "patterns": [
            "fertilizer for rice", "best fertilizer for rice",
            "paddy fertilizer", "fertilizer for paddy",
            "rice fertilizer recommendation", "fertilizer dose rice"
        ],
        "responses": [
            "🌿 Fertilizer Guide for Rice (Paddy):\n• **Nitrogen (N):** 100–120 kg/ha\n  - 1/3 at basal, 1/3 at tillering, 1/3 at panicle initiation\n• **Phosphorus (P):** 50–60 kg/ha — apply at pudding\n• **Potassium (K):** 50 kg/ha — apply at pudding\n• **Zinc Sulfate:** 25 kg/ha — deficiency is common in rice\n\n💡 Tip: Split nitrogen application reduces loss and boosts yield.",
        ]
    },
    {
        "tag": "crop_yield",
        "patterns": [
            "how to increase crop yield", "increase yield",
            "improve farm productivity", "better crop production",
            "boost yield", "maximize crop output", "higher yield tips",
            "how to get better harvest"
        ],
        "responses": [
            "📈 Tips to Increase Crop Yield:\n1. **Quality Seeds** — Use certified, high-yielding varieties (HYV)\n2. **Soil Testing** — Test soil every 2–3 years and correct deficiencies\n3. **Proper Spacing** — Avoid overcrowding for better nutrient access\n4. **Balanced Fertilization** — Use NPK as per soil test report\n5. **Irrigation Management** — Drip/sprinkler systems save water & boost yield\n6. **Pest Control** — Integrated Pest Management (IPM)\n7. **Crop Rotation** — Alternate crops to restore soil fertility\n8. **Organic Matter** — Add compost/FYM regularly\n\n🌱 Modern farming = Smart farming!",
        ]
    },
    {
        "tag": "soil",
        "patterns": [
            "best soil for crops", "which soil is good for farming",
            "soil types for agriculture", "soil for crops",
            "what type of soil for farming", "loamy soil", "soil health",
            "soil preparation", "how to improve soil"
        ],
        "responses": [
            "🌍 Best Soils for Farming:\n• **Loamy Soil** — Best overall! Good drainage + nutrient retention\n• **Alluvial Soil** — Excellent for wheat, rice, sugarcane (Indo-Gangetic plains)\n• **Black (Regur) Soil** — Great for cotton and soybean (Deccan Plateau)\n• **Red Soil** — Good for millets, groundnut (with irrigation)\n• **Laterite Soil** — Suitable for tea, coffee, cashew\n\n💡 Soil pH 6–7 is ideal for most crops. Always do a soil test before sowing!",
            "🌱 Improving Soil Health:\n• Add organic matter (compost, FYM)\n• Practice crop rotation\n• Avoid over-tilling\n• Maintain proper pH with lime or sulfur\n• Use green manure crops (Dhaincha, Sunhemp)"
        ]
    },
    {
        "tag": "pest_control",
        "patterns": [
            "how to control pests", "pest management", "crop diseases",
            "insect control farming", "pesticide recommendation",
            "how to protect crops from insects", "fungal disease crops"
        ],
        "responses": [
            "🐛 Integrated Pest Management (IPM):\n• **Biological Control** — Use natural predators (ladybugs, parasitoids)\n• **Chemical Control** — Use approved pesticides as last resort\n• **Cultural Control** — Crop rotation, clean seeds, proper spacing\n• **Mechanical Control** — Pheromone traps, sticky traps\n• **Resistant Varieties** — Choose disease-resistant seed varieties\n\n⚠️ Always follow label instructions for pesticide use. Safety first!",
        ]
    },
    {
        "tag": "irrigation",
        "patterns": [
            "irrigation methods", "how to irrigate crops",
            "drip irrigation", "sprinkler irrigation", "water management",
            "best irrigation for crops", "how much water for crops"
        ],
        "responses": [
            "💧 Irrigation Methods for Farming:\n• **Drip Irrigation** — Most efficient (90% water saving) — ideal for vegetables, fruits\n• **Sprinkler Irrigation** — Good for wheat, groundnut, garden crops\n• **Furrow Irrigation** — Traditional method for row crops\n• **Flood Irrigation** — Used for rice, sugarcane\n\n💡 Drip + mulching can save up to 70% water while boosting yield!",
        ]
    },
    {
        "tag": "organic_farming",
        "patterns": [
            "organic farming", "how to do organic farming",
            "natural farming", "chemical free farming",
            "organic agriculture", "biodynamic farming", "zero budget farming"
        ],
        "responses": [
            "🌿 Organic Farming Basics:\n• **No synthetic chemicals** — Use natural fertilizers (compost, vermicompost)\n• **Crop rotation** — Maintain soil health naturally\n• **Biological pest control** — Neem oil, trichoderma\n• **Cover crops** — Prevent erosion and add organic matter\n• **Certification** — Get organic certification for premium market prices\n\n✅ Organic produce fetches 20–40% higher market price!",
        ]
    },
    {
        "tag": "crop_disease",
        "patterns": [
            "crop disease", "plant disease", "yellow leaves",
            "brown spots on leaves", "leaf blight", "rust disease",
            "powdery mildew", "root rot", "diseased plants"
        ],
        "responses": [
            "🍂 Common Crop Diseases & Remedies:\n• **Leaf Rust** → Apply Mancozeb fungicide\n• **Powdery Mildew** → Sulfur-based fungicide or neem oil\n• **Root Rot** → Improve drainage, use Trichoderma\n• **Yellow Leaves (Chlorosis)** → Check for nitrogen/iron deficiency\n• **Blight** → Use Copper Oxychloride spray\n\n💡 Early detection is key! Scout fields regularly. 🔍",
        ]
    },
    {
        "tag": "name",
        "patterns": [
            "what is your name", "who are you", "what should i call you",
            "your name", "tell me your name", "what are you"
        ],
        "responses": [
            "I'm **AgroBot** 🌾— your AI-powered Agriculture Assistant!",
            "Call me **AgroBot**! I'm built with Python, Flask & scikit-learn to help farmers. 🤖🌱",
            "I'm **AgroBot** — combining NLP + Machine Learning + Weather API for smart farming! 🚜"
        ]
    },
    {
        "tag": "help",
        "patterns": [
            "help", "what can you do", "capabilities", "features",
            "how can you help", "what do you know", "assist me"
        ],
        "responses": [
            "🌾 I can help you with:\n• 🌱 **Crop Advice** — Best crops for summer/winter\n• 🚜 **Farming Guides** — How to grow rice, wheat, etc.\n• 🧪 **Fertilizers** — What fertilizer to use\n• 📈 **Yield Tips** — How to increase production\n• 🌍 **Soil Info** — Best soil types for farming\n• 🌤 **Weather** — Try 'weather in Bangalore'\n• 🐛 **Pest Control** — IPM strategies\n\nJust type your question! 😊"
        ]
    },
]

# ══════════════════════════════════════════════════════════
#  TRAIN ML PIPELINE  (CountVectorizer + Naive Bayes)
# ══════════════════════════════════════════════════════════
sentences, labels = [], []
for intent in intents:
    for pattern in intent["patterns"]:
        sentences.append(pattern.lower())
        labels.append(intent["tag"])

model = Pipeline([
    ("vectorizer", CountVectorizer(ngram_range=(1, 2))),
    ("classifier", MultinomialNB(alpha=0.5)),
])
model.fit(sentences, labels)

tag_responses = {i["tag"]: i["responses"] for i in intents}

# ══════════════════════════════════════════════════════════
#  WEATHER DETECTION HELPERS
# ══════════════════════════════════════════════════════════
WEATHER_PATTERN = re.compile(
    r"\b(weather|temperature|temp|forecast|humidity|rain|rainfall|"
    r"sunny|cold|hot|climate|wind|cloudy|snow|storm|drizzle|heatwave|monsoon)\b",
    re.IGNORECASE,
)

CITY_PATTERNS = [
    re.compile(r"\b(?:weather|temperature|temp|forecast|climate|rainfall|rain)\s+(?:in|at|for|of)\s+([a-zA-Z\s]+?)(?:\?|$|today|now|currently)", re.IGNORECASE),
    re.compile(r"\bin\s+([a-zA-Z\s]+?)(?:\s+(?:weather|temperature|temp|forecast|rainfall|today|now)|\?|$)", re.IGNORECASE),
    re.compile(r"^(?:weather|temperature|temp|rainfall)\s+([a-zA-Z\s]+?)(?:\?|$)", re.IGNORECASE),
]

STOP_WORDS = {"the", "a", "an", "is", "it", "what", "how", "tell", "me",
              "today", "now", "currently", "outside", "like", "please", "give"}


def extract_city(message: str) -> str | None:
    for pattern in CITY_PATTERNS:
        m = pattern.search(message)
        if m:
            city = m.group(1).strip()
            city = re.sub(r"\s+(today|now|currently|please|outside)$", "", city, flags=re.IGNORECASE).strip()
            if city and city.lower() not in STOP_WORDS and len(city) > 1:
                return city
    return None


def fetch_weather(city: str) -> dict:
    try:
        params = {"key": WEATHER_API_KEY, "q": city, "aqi": "no"}
        res = requests.get(WEATHER_URL, params=params, timeout=6)
        if res.status_code == 200:
            data = res.json()
            loc  = data["location"]
            cur  = data["current"]
            return {
                "success":   True,
                "city":      loc["name"],
                "country":   loc["country"],
                "temp_c":    cur["temp_c"],
                "feels_c":   cur["feelslike_c"],
                "condition": cur["condition"]["text"],
                "humidity":  cur["humidity"],
                "wind_kph":  cur["wind_kph"],
                "icon":      "https:" + cur["condition"]["icon"],
            }
        elif res.status_code == 400:
            return {"success": False, "error": f"City **'{city}'** not found. Please check the spelling."}
        else:
            return {"success": False, "error": "Weather service is unavailable right now. Try again later."}
    except requests.Timeout:
        return {"success": False, "error": "The weather API timed out. Please try again."}
    except requests.RequestException:
        return {"success": False, "error": "Network error while fetching weather data."}


def format_weather(w: dict) -> str:
    return (
        f"🌍 **{w['city']}, {w['country']}**\n\n"
        f"🌡 Temperature: **{w['temp_c']}°C** (feels like {w['feels_c']}°C)\n"
        f"⛅ Condition: **{w['condition']}**\n"
        f"💧 Humidity: **{w['humidity']}%**\n"
        f"💨 Wind: **{w['wind_kph']} km/h**\n\n"
        f"🌾 *Farming Tip: Plan irrigation based on current weather conditions!*"
    )


# ══════════════════════════════════════════════════════════
#  MAIN ROUTING LOGIC
# ══════════════════════════════════════════════════════════
def get_response(user_message: str) -> dict:
    msg       = user_message.strip()
    msg_lower = msg.lower()

    # ── A. Weather query detected ──────────────────────────
    if WEATHER_PATTERN.search(msg_lower):
        city = extract_city(msg_lower)

        if not city:
            return {
                "response": "🌤 Sure! Which city's weather do you want?\nTry: *'weather in Bangalore'* or *'rainfall in Delhi'*",
                "source":   "weather",
                "type":     "ask_city",
            }

        weather = fetch_weather(city)

        if weather["success"]:
            return {
                "response": format_weather(weather),
                "source":   "weather",
                "type":     "weather_data",
                "weather":  weather,
            }
        else:
            return {
                "response": f"⚠️ {weather['error']}",
                "source":   "weather",
                "type":     "error",
            }

    # ── B. NLP classifier (Naive Bayes) ───────────────────
    predicted_tag = model.predict([msg_lower])[0]
    confidence    = model.predict_proba([msg_lower]).max()

    if confidence >= 0.20:
        return {
            "response":   random.choice(tag_responses[predicted_tag]),
            "source":     "dataset",
            "intent":     predicted_tag,
            "confidence": round(float(confidence), 2),
        }

    # ── C. Fallback ────────────────────────────────────────
    return {
        "response": (
            "🤔 Sorry, I didn't understand your question.\n\n"
            "Here's what I can help with:\n"
            "• 🌱 *'best crop for summer'*\n"
            "• 🌾 *'how to grow wheat'*\n"
            "• 🧪 *'fertilizer for rice'*\n"
            "• 📈 *'how to increase crop yield'*\n"
            "• 🌤 *'weather in Pune'*\n"
            "• 💡 Type *'help'* for more options!"
        ),
        "source": "fallback",
        "intent": "unknown",
    }


# ══════════════════════════════════════════════════════════
#  FLASK ROUTES
# ══════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data    = request.get_json()
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"response": "Please type a message! 😊", "source": "system"})

    return jsonify(get_response(message))


if __name__ == "__main__":
    print("AgroBot running at http://127.0.0.1:5000")
    app.run(debug=True)
