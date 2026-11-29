from flask import Flask, render_template
import subprocess
import sys
import os
import webbrowser
from threading import Timer

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html", info=None)

@app.route("/start", methods=["POST"])
def start():
    script_path = "hand_gesture_doodle.py"

    if os.path.exists(script_path):
        subprocess.Popen([sys.executable, script_path])
        info = "Opening camera, please wait..."
    else:
        info = "Error: hand_gesture_doodle.py not found."

    return render_template("index.html", info=info)


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")


if __name__ == "__main__":
    Timer(1, open_browser).start()
    app.run(debug=True)