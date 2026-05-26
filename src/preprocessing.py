import librosa
import noisereduce as nr
import numpy as np

class AudioPreprocessor:
    def __init__(self, target_sr=16000, frame_length_ms=30, noise_profile_ms=100):
        self.target_sr = target_sr
        self.frame_length_ms = frame_length_ms
        self.noise_profile_ms = noise_profile_ms

    def normalize_amplitude(self, audio, target_db=-1.0):
        peak = np.max(np.abs(audio))
        if peak == 0: 
            return audio
        factor = (10 ** (target_db / 20)) / peak
        return audio * factor

    def reduce_noise(self, audio):
        noise_samples = int(self.target_sr * (self.noise_profile_ms / 1000.0))
        if len(audio) <= noise_samples:
            return audio
        noise_clip = audio[:noise_samples]
        return nr.reduce_noise(y=audio, y_noise=noise_clip, sr=self.target_sr)

    def vad_filter(self, audio, threshold_multiplier=1.5):
        frame_length = int(self.target_sr * (self.frame_length_ms / 1000.0))
        noise_samples = int(self.target_sr * (self.noise_profile_ms / 1000.0))
        
        if len(audio) <= noise_samples:
            return audio

        baseline_rms = np.sqrt(np.mean(audio[:noise_samples]**2))
        adaptive_threshold = baseline_rms * threshold_multiplier

        filtered_chunks = []
        for i in range(0, len(audio), frame_length):
            frame = audio[i:i+frame_length]
            if len(frame) == 0: 
                break
            rms = np.sqrt(np.mean(frame**2))
            if rms > adaptive_threshold:
                filtered_chunks.append(frame)
        
        result = np.concatenate(filtered_chunks) if filtered_chunks else audio
        if len(result) == 0:
            result = np.zeros(self.target_sr)
        return result

    def to_16bit_pcm(self, audio):
        audio_int16 = (audio * 32767).astype(np.int16)
        return audio_int16.astype(np.float32) / 32767

    def process(self, file_path):
        audio, _ = librosa.load(file_path, sr=self.target_sr, mono=True)
        audio = self.normalize_amplitude(audio)
        audio = self.reduce_noise(audio)
        audio = self.vad_filter(audio)
        audio = self.to_16bit_pcm(audio)
        return audio