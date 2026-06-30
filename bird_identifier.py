#!/usr/bin/env python3
"""
Simple BirdNET bird identification from live microphone audio.
Identifies birds and prints their names in real-time.
"""

import os
import logging
import json
import numpy as np
import time
from collections import defaultdict
from pathlib import Path

try:
    import sounddevice as sd
except Exception:
    print("sounddevice package not installed. Please install it with: pip install sounddevice")
    sd = None


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}")


try:
    import pyaudio
except Exception:
    log("PyAudio package not installed. Please install it with: pip install pyaudio")
    exit(1)

# Reduce TensorFlow/BirdNET console noise during startup.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
logging.getLogger("absl").setLevel(logging.ERROR)

try:
    import tensorflow as tf
except Exception as exc:
    log(f"TensorFlow package could not be imported: {exc}")
    log("Install TensorFlow with: pip install tensorflow")
    exit(1)

# Configuration
SAMPLE_RATE = 48000
CHUNK_DURATION = 3  # seconds
CONFIDENCE_THRESHOLD = 0.3
AUDIO_PLAYBACK_TIMES = 2  # Number of times to play back detected audio


class BirdIdentifier:
    def __init__(self):
        self.sample_rate = SAMPLE_RATE
        self.chunk_duration = CHUNK_DURATION
        self.step_duration = 1  # seconds
        self.step_samples = int(self.sample_rate * self.step_duration)
        self.chunk_samples = int(self.sample_rate * self.chunk_duration)
        self.confidence_threshold = CONFIDENCE_THRESHOLD
        self.audio_playback_times = AUDIO_PLAYBACK_TIMES

        model_dir = Path(__file__).resolve().parent / "models"
        self.model_path = model_dir / "BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite"
        self.labels_path = model_dir / "BirdNET_GLOBAL_6K_V2.4_Model_FP16_Labels.txt"

        log("Initializing TensorFlow Lite model...")
        try:
            self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()[0]
            self.output_details = self.interpreter.get_output_details()[0]
            self.labels = self._load_labels(self.labels_path)
            self.english_labels = self._load_english_labels(model_dir / "labels_en.json")
        except Exception as e:
            log(f"Error initializing TensorFlow Lite model: {e}")
            raise
        log("TensorFlow Lite model ready!")

    def _load_labels(self, label_path):
        if not label_path.is_file():
            raise FileNotFoundError(f"Label file not found: {label_path}")
        with open(label_path, "r", encoding="utf8") as f:
            return [line.strip() for line in f if line.strip()]

    def _load_english_labels(self, label_path):
        """Load English translations for bird species."""
        if not label_path.is_file():
            log(f"Warning: English labels file not found at {label_path}")
            return {}
        try:
            with open(label_path, "r", encoding="utf8") as f:
                return json.load(f)
        except Exception as e:
            log(f"Warning: Could not load English labels: {e}")
            return {}

    def _get_display_name(self, latin_name):
        """Get English name if available, otherwise return latin name."""
        return self.english_labels.get(latin_name, latin_name)

    def _play_audio(self, audio_chunk):
        """Play audio chunk back through speakers."""
        if sd is None:
            return
        try:
            # Ensure audio is in the right format
            if isinstance(audio_chunk, np.ndarray):
                audio = audio_chunk.copy()
            else:
                audio = np.asarray(audio_chunk)
            
            # Normalize to avoid clipping
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val * 0.95
            
            log(f"Playing audio {self.audio_playback_times} times...")
            for _ in range(self.audio_playback_times):
                sd.play(audio, samplerate=self.sample_rate, blocking=True)
            log(f"Playback complete")
        except Exception as e:
            log(f"Error playing audio: {e}")

    def _predict_from_buffer(self, audio_norm):
        if audio_norm.dtype != np.float32:
            audio_norm = audio_norm.astype(np.float32)

        if audio_norm.ndim != 1:
            audio_norm = audio_norm.flatten()

        expected_length = int(self.input_details["shape"][1])
        if audio_norm.shape[0] != expected_length:
            raise ValueError(
                f"Audio chunk length {audio_norm.shape[0]} does not match model input length {expected_length}"
            )

        input_tensor = np.expand_dims(audio_norm, axis=0)
        self.interpreter.resize_tensor_input(self.input_details["index"], input_tensor.shape, strict=True)
        self.interpreter.allocate_tensors()
        self.interpreter.set_tensor(self.input_details["index"], input_tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details["index"])
        return output[0]

    def identify_birds(self, audio_chunk):
        """
        Identify birds in audio chunk.

        Args:
            audio_chunk: numpy array of audio samples

        Returns:
            list of tuples (species_name, confidence_score)
        """
        try:
            # Normalize and prepare audio
            if not isinstance(audio_chunk, np.ndarray):
                audio_chunk = np.asarray(audio_chunk, dtype=np.float32)
            if audio_chunk.ndim > 1:
                audio_chunk = audio_chunk.flatten()
            #maxv = np.max(np.abs(audio_chunk))
            #if maxv > 0:
                #audio_norm = (audio_chunk / maxv).astype(np.float32)
            #else:
            audio_norm = audio_chunk.astype(np.float32)

            raw_scores = self._predict_from_buffer(audio_norm)

            if raw_scores is None or raw_scores.size == 0:
                return []

            # BirdNET TFLite outputs logits; convert to probabilities with sigmoid.
            confidences = 1.0 / (1.0 + np.exp(-raw_scores.astype(np.float32)))
            species_indices = np.argsort(confidences)[::-1]
            detections = []
            for idx in species_indices:
                score = float(confidences[idx])
                if score < self.confidence_threshold:
                    break
                latin_name = self.labels[idx] if idx < len(self.labels) else f"species_{idx}"
                display_name = self._get_display_name(latin_name)
                detections.append((display_name, score))

            return detections
        except Exception as e:
            log(f"Error during analysis: {e}")
            return []

    def run_live(self, duration=None):
        """
        Run live bird identification from microphone.

        Args:
            duration: Duration to listen in seconds (None for infinite)
        """
        log(f"\nListening for birds... (Analysis window: {self.chunk_duration}s, step: {self.step_duration}s)")
        log("Press Ctrl+C to stop\n")

        detected_birds = defaultdict(int)
        detection_history = []
        start_time = time.time()

        audio_interface = pyaudio.PyAudio()
        try:
            stream = audio_interface.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.step_samples
            )
        except Exception as e:
            log(f"Could not open audio stream: {e}")
            audio_interface.terminate()
            return

        # Rolling buffer for sliding-window audio analysis
        buffer = np.zeros(self.chunk_samples, dtype=np.float32)
        buffer_filled = 0

        try:
            while True:
                # Capture the next 1-second audio segment
                log("Recording next 1-second audio segment...")
                data = stream.read(self.step_samples, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                audio_chunk /= np.iinfo(np.int16).max

                # Shift the rolling buffer and append newest audio
                if self.step_samples < self.chunk_samples:
                    buffer[:-self.step_samples] = buffer[self.step_samples:]
                    buffer[-self.step_samples:] = audio_chunk
                else:
                    buffer = audio_chunk[-self.chunk_samples:]

                buffer_filled = min(buffer_filled + self.step_samples, self.chunk_samples)

                # Basic audio-level analysis to verify microphone input
                try:
                    peak = float(np.max(np.abs(audio_chunk))) if audio_chunk.size else 0.0
                    rms = float(np.sqrt(np.mean(np.square(audio_chunk)))) if audio_chunk.size else 0.0
                    db = 20.0 * np.log10(rms + 1e-9)
                    #log(f"Audio level - peak: {peak:.3f}, RMS: {rms:.3f}, dBFS: {db:.1f}")
                except Exception:
                    log("Audio level - could not compute metrics on chunk")

                detections = []
                if buffer_filled >= self.chunk_samples:
                    # Identify birds using the most recent 3 seconds of audio
                    log("Identifying birds in the last 3 seconds...")
                    detections = self.identify_birds(buffer)
                else:
                    log("Waiting for enough audio to fill the analysis window...")

                if detections:
                    log(f"\n[{time.strftime('%H:%M:%S')}] Birds detected:         ")
                    for species, confidence in detections:
                        entry = {
                            "species": species,
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "confidence": round(float(confidence), 4),
                        }
                        detection_history.append(entry)
                        detected_birds[species] += 1
                        log(f"  🐦 {species} ({confidence:.2%})")
                        log(f"Detection history: {detection_history}")
                    
                    # Play back the audio chunk that contained the bird
                    log("Playing back detected audio...")
                    self._play_audio(buffer)
                    log("")
                else:
                    log("No birds detected")

                # Check duration limit
                if duration and (time.time() - start_time) > duration:
                    break

        except KeyboardInterrupt:
            log("\n\nListening stopped.")
        finally:
            stream.stop_stream()
            stream.close()
            audio_interface.terminate()

        # Summary
        if detected_birds:
            log(f"\n--- Detection Summary ---")
            sorted_birds = sorted(detected_birds.items(), key=lambda x: x[1], reverse=True)
            for species, count in sorted_birds:
                log(f"{species}: {count} detection(s)")


def main():
    """Main entry point."""
    log("=" * 50)
    log("BirdNET Live Bird Identifier")
    log("=" * 50)

    try:
        # Initialize identifier
        identifier = BirdIdentifier()

        # Run live identification
        identifier.run_live()

    except Exception as e:
        log(f"Error: {e}")
        exit(1)


if __name__ == "__main__":
    main()

