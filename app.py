"""SignSpeak — Gradio demo for Hugging Face Spaces.

Upload an image or snap a webcam photo -> detects ASL letters/digits with
bounding boxes and confidence. (For continuous real-time detection, run the
local `webcam.py` — free Spaces CPU is too slow for smooth streaming.)
"""

import glob
import os

import gradio as gr
from PIL import Image
from ultralytics import YOLO

# pick up whatever weights are shipped with the Space
_weights = (["models/best.pt"] if os.path.exists("models/best.pt")
            else sorted(glob.glob("models/*.pt")) or ["yolo11n.pt"])
MODEL_PATH = _weights[0]
model = YOLO(MODEL_PATH)


def detect(image, conf):
    if image is None:
        return None, "Upload or capture an image first."
    res = model.predict(image, conf=conf, verbose=False)[0]
    annotated = Image.fromarray(res.plot()[..., ::-1])  # BGR -> RGB

    if len(res.boxes) == 0:
        return annotated, "No sign detected — try a clearer hand pose / better lighting."
    # sort detections left-to-right and read them out
    order = res.boxes.xywh[:, 0].argsort()
    labels = [model.names[int(res.boxes.cls[i])] for i in order]
    confs = [float(res.boxes.conf[i]) for i in order]
    reading = " ".join(l.upper() for l in labels)
    detail = ", ".join(f"{l.upper()} ({c:.0%})" for l, c in zip(labels, confs))
    return annotated, f"Detected: {reading}\n\n{detail}"


with gr.Blocks(title="SignSpeak") as demo:
    gr.Markdown(
        "# 🤟 SignSpeak — Real-time ASL Detection\n"
        "YOLO model fine-tuned to detect **ASL letters & digits**. "
        "Upload an image or use your webcam.\n\n"
        "*Tip: for continuous live detection, run `webcam.py` locally.*")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", sources=["upload", "webcam"], label="Input")
            conf = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Confidence threshold")
            btn = gr.Button("Detect", variant="primary")
        with gr.Column():
            out_img = gr.Image(label="Detections")
            out_txt = gr.Textbox(label="Reading", lines=4)
    btn.click(detect, inputs=[inp, conf], outputs=[out_img, out_txt])

if __name__ == "__main__":
    demo.launch()
