import torch
import torch.nn as nn
from transformers import WhisperProcessor, WhisperForConditionalGeneration, AutoTokenizer, AutoModelForSequenceClassification

class LinguisticClassifier(nn.Module):
    def __init__(self, whisper_ver="openai/whisper-large-v3", rubert_ver="DeepPavlov/rubert-base-cased", num_classes=3):
        super().__init__()
        self.whisper_processor = WhisperProcessor.from_pretrained(whisper_ver)
        self.whisper_model = WhisperForConditionalGeneration.from_pretrained(whisper_ver)
        
        self.tokenizer = AutoTokenizer.from_pretrained(rubert_ver)
        self.rubert = AutoModelForSequenceClassification.from_pretrained(rubert_ver, num_labels=num_classes)

    def transcribe(self, audio_array):
        inputs = self.whisper_processor(audio_array, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            predicted_ids = self.whisper_model.generate(inputs.input_features)
        return self.whisper_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

    def forward(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        outputs = self.rubert(**inputs)
        return torch.softmax(outputs.logits, dim=-1)