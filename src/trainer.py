import torch
import torch.nn as nn
from torch.utils.data import DataLoader

class ModelTrainer:
    def __init__(self, model, lr=2e-5, class_weights=None, accumulation_steps=4):
        self.model = model
        self.accumulation_steps = accumulation_steps
        
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()
            
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    def train_step(self, train_loader: DataLoader):
        self.model.train()
        self.optimizer.zero_grad()
        
        for i, batch in enumerate(train_loader):
            inputs, labels = batch
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss = loss / self.accumulation_steps
            
            loss.backward()
            
            if (i + 1) % self.accumulation_steps == 0 or (i + 1) == len(train_loader):
                self.optimizer.step()
                self.optimizer.zero_grad()