# Quick Setup Guide

## Step 1: Install Python Dependencies

```bash
cd c:\Projects\tit-tit-kestrel

# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

## Step 2: Run the Application

```bash
python bird_identifier.py
```

The BirdNET models will be downloaded automatically on first run (~400MB).

## Expected Files Structure

```
c:\Projects\tit-tit-kestrel\
├── bird_identifier.py
├── requirements.txt
├── README.md
└── setup.md
```

## Verification

When you run the script, you should see:
- "Initializing BirdNET analyzer..."
- "BirdNET analyzer ready!" (may take a moment on first run)
- "Listening for birds..." message
- Bird detections with confidence scores when audio is detected

That's it! You're ready to identify birds.
