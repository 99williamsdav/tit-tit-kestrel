# BirdNET Live Bird Identifier

A simple Python application that identifies birds using live audio from your microphone with BirdNET-Lite.

## Features

- 🎙️ Real-time bird identification from microphone input
- 🐦 Identifies 6,000+ bird species
- 📊 Displays confidence scores for detections
- 📈 Shows detection summary after stopping
- 🚀 Automatic model download on first run

## Requirements

- Python 3.8+
- Microphone input device
- ~500MB for model files (downloaded automatically)

## Installation

1. **Clone or download this project:**
   ```bash
   cd c:\Projects\tit-tit-kestrel
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

That's it! The BirdNET models will be downloaded automatically on first run.

## Usage

Run the application:
```bash
python bird_identifier.py
```

The program will:
1. Initialize the BirdNET analyzer (downloads models on first run)
2. Listen for audio from your microphone
3. Process audio in 3-second chunks
4. Print identified bird species with confidence scores
5. Show a summary when you press Ctrl+C

## Example Output

```
==================================================
BirdNET Live Bird Identifier
==================================================
Initializing BirdNET analyzer...
BirdNET analyzer ready!

Listening for birds... (Chunk size: 3s)
Press Ctrl+C to stop

[14:32:15] Birds detected:
  🐦 Northern Cardinal (95.3%)
  🐦 Red-winged Blackbird (87.2%)

[14:32:20] Birds detected:
  🐦 American Robin (92.1%)

--- Detection Summary ---
Northern Cardinal: 2 detection(s)
Red-winged Blackbird: 1 detection(s)
American Robin: 1 detection(s)
```

## Configuration

Edit these variables in `bird_identifier.py` to customize:

- `SAMPLE_RATE` - Audio sample rate (default: 48000 Hz)
- `CHUNK_DURATION` - Duration of audio chunks to analyze (default: 3 seconds)
- `CONFIDENCE_THRESHOLD` - Minimum confidence to report detections (default: 0.5 or 50%)

## Troubleshooting

### Slow first run
- The first run downloads the BirdNET models (~400MB)
- This is a one-time operation
- Subsequent runs will be much faster

### No detections or low accuracy
- Ensure you have:
  - A clear microphone recording
  - Actual bird sounds in the environment
  - Sufficient microphone gain
  - Try adjusting `CONFIDENCE_THRESHOLD` downward

### Slow processing
- Inference can be slow on CPU
- For faster inference, consider GPU acceleration (CUDA)

## Performance Tips

- Use a good quality microphone for better accuracy
- Minimize background noise
- Point microphone toward bird sounds
- Run on a machine with a GPU for faster inference (optional)

## References

- **BirdNET**: https://www.macaulaylibrary.org/birdnet/
- **birdnetlib**: https://github.com/jembrown/birdnetlib
- **sounddevice Documentation**: https://python-sounddevice.readthedocs.io/

## License

This application uses BirdNET model which is subject to its own license terms.
See the BirdNET project for more information.
