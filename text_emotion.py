import os

os.environ["TRANSFORMERS_NO_TF"] = "1"

from transformers import pipeline

emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    framework="pt",               # force PyTorch
    return_all_scores=True
)

text = input("Enter text: ")

results = emotion_classifier(text)
top_emotion = max(results[0], key=lambda x: x["score"])

print("\nInput Text:", text)
print("Detected Emotion:", top_emotion["label"])
print("Confidence:", round(top_emotion["score"], 2))
