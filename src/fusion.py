import torch

class LateFusionManager:
    def __init__(self, alpha=0.4, beta=0.6, threshold=0.6):
        self.alpha = alpha 
        self.beta = beta   
        self.threshold = threshold
        self.classes = ["Нейтрально", "Гнев", "Грусть"]

    def fuse(self, p_text, p_audio):
        p_final = (self.alpha * p_text) + (self.beta * p_audio)
        
        max_prob, idx = torch.max(p_final, dim=-1)
        
        if max_prob.item() < self.threshold:
            verdict = "Неопределенное (Нейтрально)"
        else:
            verdict = self.classes[idx.item()]
            
        return verdict, max_prob.item()