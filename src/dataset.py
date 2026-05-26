import json
import os
import torch
import numpy as np
from torch.utils.data import Dataset
from src.preprocessing import AudioPreprocessor

class DushaDataset(Dataset):
    def __init__(self, markup_path, audio_dir, is_train=False):
        self.audio_dir = audio_dir
        self.preprocessor = AudioPreprocessor()
        self.is_train = is_train
        self.data = []
        self.label_map = {"neutral": 0, "angry": 1, "sadness": 2}
        
        with open(markup_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                emotion = item.get("emotion")
                
                if emotion in self.label_map:
                    self.data.append({
                        "audio_path": os.path.join(self.audio_dir, item["audio_path"]),
                        "text": item["text"],
                        "label": self.label_map[emotion]
                    })

    def augment(self, audio):
        if np.random.rand() < 0.3:
            noise_amp = 0.005 * np.random.uniform() * np.amax(audio)
            audio = audio + noise_amp * np.random.normal(size=audio.shape[0])
        if np.random.rand() < 0.3:
            shift = np.random.randint(1, int(16000 * 0.1))
            audio = np.roll(audio, shift)
        return audio

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        clean_audio = self.preprocessor.process(item["audio_path"])
        
        if self.is_train:
            clean_audio = self.augment(clean_audio)
        
        return {
            "audio": torch.tensor(clean_audio, dtype=torch.float32),
            "text": item["text"],
            "label": torch.tensor(item["label"], dtype=torch.long)
        }