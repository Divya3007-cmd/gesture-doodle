# ✋ Gesture Doodle

Draw in the air with your finger. Gesture Doodle uses a normal webcam, **MediaPipe** hand tracking and **OpenCV** to turn hand movements into drawings, with no extra hardware. It can also read what you wrote using OCR.

## Features
- **Air drawing:** raise your index finger to draw on a virtual canvas.
- **Colour palette:** touch a colour box at the top of the screen to switch colours.
- **Eraser:** touch the eraser box to erase strokes.
- **Smooth lines:** a One Euro filter removes hand jitter for clean strokes.
- **Handwriting recognition:** press `R` to read the drawn letters and numbers with Tesseract OCR.
- **Session recording:** every session is saved as a video in `recordings/`.
- **Web launcher:** a small Flask page starts the camera with one click.

## Controls
| Action | How |
|---|---|
| Draw | Index finger up |
| Change colour | Touch a colour box |
| Erase | Touch the eraser box |
| Recognise text | `R` |
| Clear canvas | `C` |
| Quit | `Q` |

## Tech stack
Python · OpenCV · MediaPipe · NumPy · Tesseract OCR (pytesseract) · Flask · HTML/CSS/JS

## Getting started
1. Install **Python 3.10 or 3.11**.
2. Install **Tesseract OCR**. The code expects it at `C:\Program Files\Tesseract-OCR\tesseract.exe`; change the path at the top of `hand_gesture_doodle.py` if yours is different.
3. Install the Python packages:
   ```
   pip install -r requirements.txt
   ```
4. Start the app:
   ```
   python app.py
   ```
   The browser opens at http://127.0.0.1:5000. Click **Start Gesture Doodle**. You can also run `python hand_gesture_doodle.py` directly.

## Project structure
```
app.py                  Flask launcher
hand_gesture_doodle.py  Main drawing + OCR app
import cv2.py           Earlier prototype (draw / undo / redo)
test_camera.py          Webcam check
templates/, static/     Launcher web page
flutter_application_1/  Flutter starter project (not used by the main app)
```

## Author
**Divya A** · B.Sc. Artificial Intelligence & Machine Learning, Nehru Arts and Science College · [LinkedIn](https://www.linkedin.com/in/divya-a-aiml) · [GitHub](https://github.com/Divya3007-cmd)
