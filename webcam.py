"""SignSpeak — real-time ASL detection from your webcam.

Detects ASL letters/digits live, and builds a "sentence" when you hold a sign
steady for a moment.

Controls (while the window is focused):
    space  -> add a space to the sentence
    c      -> clear the sentence
    q      -> quit

Run:
    pip install ultralytics opencv-python      # full opencv for the GUI window
    python webcam.py
"""

import argparse
import time
from collections import deque

import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best.pt", help="trained YOLO weights")
    ap.add_argument("--cam", type=int, default=0, help="webcam index")
    ap.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    ap.add_argument("--hold", type=int, default=12,
                    help="frames a letter must persist before it's committed")
    args = ap.parse_args()

    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam {args.cam}")

    recent = deque(maxlen=args.hold)   # recent top predictions
    sentence = ""
    last_committed = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        res = model(frame, conf=args.conf, verbose=False)[0]
        annotated = res.plot()

        # current top detection (highest confidence box)
        current = None
        if len(res.boxes) > 0:
            best = res.boxes.conf.argmax().item()
            current = model.names[int(res.boxes.cls[best].item())]
        recent.append(current)

        # commit a letter once it has been stable for `hold` frames
        if (len(recent) == recent.maxlen and current is not None
                and all(r == current for r in recent) and current != last_committed):
            sentence += current
            last_committed = current
        if current is None:
            last_committed = None   # allow the same letter twice after a gap

        # overlay the running sentence
        h = annotated.shape[0]
        cv2.rectangle(annotated, (0, h - 50), (annotated.shape[1], h), (0, 0, 0), -1)
        cv2.putText(annotated, f"> {sentence}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("SignSpeak  (space=space, c=clear, q=quit)", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            sentence += " "
        elif key == ord("c"):
            sentence = ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
