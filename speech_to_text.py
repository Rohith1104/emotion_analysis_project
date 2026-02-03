import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

import whisper

model = whisper.load_model("base")

result = model.transcribe("audio/sample.wav")

print("\nDetected Text:")
print(result["text"])
