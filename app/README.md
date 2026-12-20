# Alora app (Flutter)

Patient companion + caregiver alerts, talking to the Alora FastAPI backend.

## Run the backend first

    cd ..
    source .venv/bin/activate
    pip install fastapi uvicorn
    PYTHONPATH=src uvicorn alora.api.server:app --reload --port 8000

## Run the app

    cd app
    flutter pub get
    flutter run

Set the API base URL in `lib/main.dart` (`kApiBaseUrl`):
- Desktop / web / iOS simulator: `http://localhost:8000`
- Android emulator: `http://10.0.2.2:8000` (the emulator's alias for the host machine)
- A physical phone: your computer's LAN IP, e.g. `http://192.168.1.20:8000`
