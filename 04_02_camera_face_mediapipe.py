#!/usr/bin/env python3
"""OAK-D Pro Face Mesh using DepthAI 3.x and MediaPipe.

Uses the legacy MediaPipe Solutions API when installed; otherwise uses
MediaPipe Tasks and downloads the required model on the first run.
"""

import shutil
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import depthai as dai
import mediapipe as mp


WIDTH, HEIGHT, FPS = 1280, 720, 30
MODEL_NAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def get_model_path():
    """Download the official model once, beside this script."""
    path = Path(__file__).resolve().with_name(MODEL_NAME)
    if path.is_file() and path.stat().st_size > 0:
        return str(path)

    partial = path.with_suffix(".task.part")
    print(f"Downloading {MODEL_NAME} (first run only)...", flush=True)
    try:
        with urlopen(MODEL_URL, timeout=30) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target)
        partial.replace(path)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {MODEL_NAME}. Download it from {MODEL_URL} "
            f"and save it in {path.parent}."
        ) from exc
    return str(path)


def create_tracker():
    """Return a MediaPipe tracker and whether it uses the Tasks API."""
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        print("Using MediaPipe Solutions")
        return mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ), False

    print("Using MediaPipe Tasks")
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=get_model_path()),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options), True


def pixel_positions(landmarks, frame, min_visibility=0.0):
    """Convert normalized landmark coordinates to visible pixel positions."""
    height, width = frame.shape[:2]
    positions = []
    for landmark in landmarks:
        visibility = getattr(landmark, "visibility", None)
        if (
            0 <= landmark.x <= 1 and 0 <= landmark.y <= 1
            and (visibility is None or visibility >= min_visibility)
        ):
            positions.append((
                min(width - 1, int(landmark.x * width)),
                min(height - 1, int(landmark.y * height)),
            ))
        else:
            positions.append(None)
    return positions


def draw_connections(frame, landmarks, connections, color=(0, 255, 0),
                     thickness=2, min_visibility=0.0):
    points = pixel_positions(landmarks, frame, min_visibility)
    for connection in connections:
        a, b = connection.start, connection.end
        if a < len(points) and b < len(points):
            if points[a] is not None and points[b] is not None:
                cv2.line(frame, points[a], points[b], color, thickness)


def draw_legacy(frame, results):
    mesh = mp.solutions.face_mesh
    styles = mp.solutions.drawing_styles
    drawing = mp.solutions.drawing_utils
    for landmarks in results.multi_face_landmarks or []:
        drawing.draw_landmarks(
            frame, landmarks, mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=styles.get_default_face_mesh_tesselation_style(),
        )
        drawing.draw_landmarks(
            frame, landmarks, mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=styles.get_default_face_mesh_contours_style(),
        )


def draw_tasks(frame, results):
    mesh = mp.tasks.vision.FaceLandmarksConnections
    for landmarks in results.face_landmarks:
        draw_connections(frame, landmarks, mesh.FACE_LANDMARKS_TESSELATION,
                         color=(180, 180, 180), thickness=1)
        draw_connections(frame, landmarks, mesh.FACE_LANDMARKS_CONTOURS,
                         color=(0, 255, 0), thickness=1)


def main():
    try:
        tracker, use_tasks = create_tracker()
        with tracker, dai.Pipeline() as pipeline:
            camera = pipeline.create(dai.node.Camera).build(
                dai.CameraBoardSocket.CAM_A
            )
            output = camera.requestOutput(
                size=(WIDTH, HEIGHT),
                type=dai.ImgFrame.Type.BGR888i,
                fps=FPS,
            )
            # Keep the latest frame when detection is slower than the camera.
            queue = output.createOutputQueue(maxSize=1, blocking=False)
            pipeline.start()

            print("OAK-D Pro with Face Mesh")
            print("Press 'q' to quit")
            last_timestamp_ms = -1

            while pipeline.isRunning():
                message = queue.tryGet()
                if message is not None:
                    frame = message.getCvFrame().copy()
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    if use_tasks:
                        image = mp.Image(
                            image_format=mp.ImageFormat.SRGB, data=rgb_frame
                        )
                        timestamp_ms = max(
                            time.monotonic_ns() // 1_000_000, last_timestamp_ms + 1
                        )
                        last_timestamp_ms = timestamp_ms
                        results = tracker.detect_for_video(image, timestamp_ms)
                        draw_tasks(frame, results)
                    else:
                        results = tracker.process(rgb_frame)
                        draw_legacy(frame, results)

                    cv2.imshow("OAK-D Pro Face", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
