import torch
import numpy as np
from torch.utils.data import DataLoader
from src.dataset import DushaDataset
from src.acoustic_branch import AcousticClassifier
from src.trainer import ModelTrainer

def collate_fn(batch):
    audios = [item["audio"] for item in batch]
    labels = [item["label"] for item in batch]
    
    max_len = max([a.size(0) for a in audios])
    padded_audios = torch.zeros(len(audios), max_len)
    
    for i, a in enumerate(audios):
        padded_audios[i, :a.size(0)] = a
        
    return padded_audios, torch.stack(labels)

def main():
    markup_path = "path/to/dusha/train.jsonl"
    audio_dir = "path/to/dusha/audio/"
    
    dataset = DushaDataset(markup_path, audio_dir, is_train=True)
    
    labels = [item["label"] for item in dataset.data]
    class_counts = np.bincount(labels)
    total_samples = len(labels)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    model = AcousticClassifier()
    trainer = ModelTrainer(
        model, 
        lr=2e-5, 
        class_weights=class_weights_tensor, 
        accumulation_steps=4
    )
    
    epochs = 3
    for epoch in range(epochs):
        trainer.train_step(dataloader)
        
    torch.save(model.state_dict(), "acoustic_model.pt")

if __name__ == "__main__":
    main()