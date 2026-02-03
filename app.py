import os
from flask import jsonify
import warnings
warnings.filterwarnings("ignore")

os.environ["TRANSFORMERS_NO_TF"] = "1"

from flask import Flask, render_template, request
import whisper
from transformers import pipeline

app = Flask(__name__)

# Load models once
whisper_model = whisper.load_model("base")

emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    framework="pt",
    top_k=None
)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    if "audio" not in request.files:
        return "No audio file uploaded"

    audio_file = request.files["audio"]
    audio_path = "audio/uploaded.wav"
    audio_file.save(audio_path)

    # Speech → Text
    speech_result = whisper_model.transcribe(audio_path)
    text = speech_result["text"]

    # Text → Emotion
    emotion_result = emotion_classifier(text)
    top_emotion = max(emotion_result[0], key=lambda x: x["score"])

    from flask import jsonify

    return jsonify({
        "text": text,
        "emotion": top_emotion["label"],
        "confidence": round(top_emotion["score"], 2)
    })



if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
