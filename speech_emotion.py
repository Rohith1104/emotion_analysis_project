import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

import whisper
from transformers import pipeline

# Load models
whisper_model = whisper.load_model("base")

emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    framework="pt",
    top_k=None   # replaces return_all_scores
)

# Speech → Text
speech_result = whisper_model.transcribe(
    r"E:\emotion_analysis_project\audio\sample.wav"
)
text = speech_result["text"]

# Text → Emotion
emotion_result = emotion_classifier(text)
top_emotion = max(emotion_result[0], key=lambda x: x["score"])

print("\nDetected Text:")
print(text)

print("\nDetected Emotion:")
print(top_emotion["label"])

print("Confidence:")
print(round(top_emotion["score"], 2))
