# Android Demo

This demo keeps inference on the Mac and uses the Android phone as a recording
and UI client.

The Android app records one keyword, saves it as a 16 kHz mono WAV file, sends
it to the local Python server, and displays the predicted keyword and top-5
probabilities.

This is not on-device ASR yet. It is a practical end-to-end mobile interaction
demo for a trained TinyCNN keyword classifier.

## Requirements

- Android Studio with Android SDK installed
- Android phone with Developer Options and USB Debugging enabled
- Type-C cable connecting the phone to the Mac
- Python dependencies installed from `requirements.txt`
- Trained checkpoint:

```text
outputs/checkpoints/best_tiny_cnn.pt
```

## Step 1: Start The Python Server

From the project root:

```bash
python scripts/serve_keyword_api.py --checkpoint outputs/checkpoints/best_tiny_cnn.pt
```

The server exposes:

- `GET /health`
- `POST /predict`

## Step 2: Connect The Phone

Connect the Android phone to the Mac with a Type-C cable.

## Step 3: Enable USB Debugging

On the Android phone:

1. Open Settings.
2. Go to About phone.
3. Tap Build number several times to enable Developer Options.
4. Open Developer Options.
5. Enable USB Debugging.
6. Accept the debugging prompt when the phone asks.

## Step 4: Check The Device Connection

In a terminal:

```bash
adb devices
```

You should see the phone listed as `device`.

## Step 5: Forward Android Localhost To Mac Localhost

Run:

```bash
adb reverse tcp:8000 tcp:8000
```

This makes the Android app's `http://127.0.0.1:8000/predict` reach the Python
server running on the Mac.

You can check the reverse rule with:

```bash
adb reverse --list
```

If the app says `unexpected end of stream`, check these first:

1. The Python server is still running.
2. `adb devices` shows the phone as `device`, not `unauthorized`.
3. `adb reverse tcp:8000 tcp:8000` was run after plugging in the phone.
4. Opening `http://127.0.0.1:8000/health` on the phone browser returns
   `{"status":"ok"}`.
5. Rebuild and reinstall the app after pulling the latest Android code.

## Step 6: Build And Run The Android App

Open this folder in Android Studio:

```text
android_demo/
```

Then:

1. Let Android Studio sync the Gradle project.
2. Select the connected phone.
3. Click Run.

The app title is `Mini ASR Demo`.

## Step 7: Try A Keyword

1. Tap `Record`.
2. Say one supported keyword clearly.
3. Tap `Stop & Predict`.
4. Read the predicted keyword, confidence, and top-5 probabilities.

Supported labels:

The supported labels are the labels stored in the checkpoint. A compact demo
can use yes,no,up,down,stop.

## Local Server Test

You can test the server without Android:

```bash
python scripts/serve_keyword_api.py --checkpoint outputs/checkpoints/best_tiny_cnn.pt
```

In another terminal:

```bash
python - <<'PY'
import requests

with open("data/raw/speech_commands_v0.02/yes/00f0204f_nohash_0.wav", "rb") as audio:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"file": ("sample.wav", audio, "audio/wav")},
        timeout=30,
    )

print(response.status_code)
print(response.json())
PY
```

## Limitations

- The model runs on the Mac, not on Android.
- The app must be connected with USB debugging and `adb reverse`.
- The app records one short keyword at a time.
- The model recognizes only the labels stored in the selected checkpoint.
- This is a learning demo, not a production mobile ASR app.
