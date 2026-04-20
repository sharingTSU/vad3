import struct
import wave
import io
from typing import Optional, List


class AudioRecorder:
    def __init__(self, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2):
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self._current_buffer: List[bytes] = []
        self._is_recording: bool = False
    
    def start_segment(self):
        self._current_buffer = []
        self._is_recording = True
    
    def add_audio_data(self, audio_data: bytes):
        if self._is_recording:
            self._current_buffer.append(audio_data)
    
    def end_segment(self) -> Optional[bytes]:
        if not self._is_recording:
            return None
        
        self._is_recording = False
        
        if not self._current_buffer:
            return None
        
        combined_data = b''.join(self._current_buffer)
        
        wav_buffer = io.BytesIO()
        
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(self.sample_width)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(combined_data)
        
        wav_buffer.seek(0)
        return wav_buffer.read()
    
    @staticmethod
    def convert_float32_to_int16(audio_data: bytes) -> bytes:
        float_array = struct.unpack(f'{len(audio_data) // 4}f', audio_data)
        int16_array = []
        for sample in float_array:
            clipped = max(-1.0, min(1.0, sample))
            int16_sample = int(clipped * 32767)
            int16_array.append(int16_sample)
        return struct.pack(f'{len(int16_array)}h', *int16_array)
    
    @staticmethod
    def pcm_to_wav(pcm_data: bytes, sample_rate: int = 16000, 
                    channels: int = 1, sample_width: int = 2) -> bytes:
        wav_buffer = io.BytesIO()
        
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(sample_width)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm_data)
        
        wav_buffer.seek(0)
        return wav_buffer.read()
