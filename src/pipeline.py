import torch
from src.preprocessing import AudioPreprocessor
from src.acoustic_branch import AcousticClassifier
from src.linguistic_branch import LinguisticClassifier
from src.fusion import LateFusionManager

def analyze_call(file_path):
    prep = AudioPreprocessor()
    acoustic = AcousticClassifier()
    linguistic = LinguisticClassifier()
    fusion = LateFusionManager()

    clean_audio = prep.process(file_path)

    with torch.no_grad():
        p_audio = acoustic(clean_audio)
        transcription = linguistic.transcribe(clean_audio)
        p_text = linguistic(transcription)

    final_class, confidence = fusion.fuse(p_text, p_audio)
    
    return {
        "text": transcription,
        "emotion": final_class,
        "conf": confidence
    }