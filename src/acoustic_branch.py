import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Processor

class AcousticClassifier(nn.Module):
    def __init__(self, model_name="facebook/wav2vec2-base", num_classes=3):
        super().__init__()
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        
        self.wav2vec2.feature_extractor._freeze_parameters()

        self.classifier = nn.Linear(self.wav2vec2.config.hidden_size, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, audio_array):
        inputs = self.processor(audio_array, sampling_rate=16000, return_tensors="pt", padding=True)
        outputs = self.wav2vec2(**inputs)
        
        hidden_states = outputs.last_hidden_state
        pooled_output = torch.mean(hidden_states, dim=1) 
        
        logits = self.classifier(self.dropout(pooled_output))
        return torch.softmax(logits, dim=-1)