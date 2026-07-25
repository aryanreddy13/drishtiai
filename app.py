import os
import uuid
import cv2

from flask import Flask, render_template, request, jsonify, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename


app = Flask(__name__)

# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------

UPLOAD_FOLDER = os.path.join("static", "uploads")
RESULT_FOLDER = os.path.join("static", "results")

ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB


os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


# -------------------------------------------------------
# LOAD TRAINED MODEL
# -------------------------------------------------------

MODEL_PATH = os.path.join("models", "best.pt")

print("Loading YOLO cheating detection model...")
model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("Classes:", model.names)


# -------------------------------------------------------
# CHEATING CONFIGURATION
# -------------------------------------------------------

# Classes directly related to suspicious / cheating behaviour.
#
# NOTE:
# "person" is NOT considered cheating.
# "hand" alone is also NOT considered cheating.
#
# You can modify these rules later.

CHEATING_CLASSES = {
    "phone",
    "chit",
    "peeking",
    "supplement-passing"
}

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.30


# -------------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------------

def get_extension(filename):
    return filename.rsplit(".", 1)[1].lower()


def allowed_file(filename):
    if "." not in filename:
        return False

    extension = get_extension(filename)

    return (
        extension in ALLOWED_VIDEO_EXTENSIONS
    )


def determine_file_type(filename):
    extension = get_extension(filename)

    if extension in ALLOWED_VIDEO_EXTENSIONS:
        return "video"

    return None


def analyse_results(results):
    """
    Convert YOLO detections into a JSON-friendly format.
    """

    detections = []
    cheating_detected = False

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            is_suspicious = class_name in CHEATING_CLASSES

            if is_suspicious:
                cheating_detected = True

            coordinates = box.xyxy[0].tolist()

            detections.append({
                "class": class_name,
                "confidence": round(confidence, 3),
                "suspicious": is_suspicious,
                "box": {
                    "x1": round(coordinates[0], 2),
                    "y1": round(coordinates[1], 2),
                    "x2": round(coordinates[2], 2),
                    "y2": round(coordinates[3], 2)
                }
            })

    return detections, cheating_detected


# -------------------------------------------------------
# IMAGE PROCESSING
# -------------------------------------------------------

def process_image(input_path, output_path):

    results = model.predict(
        source=input_path,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    detections, cheating_detected = analyse_results(results)

    # YOLO's built-in annotated frame
    annotated_frame = results[0].plot()

    cv2.imwrite(output_path, annotated_frame)

    return {
        "detections": detections,
        "cheating_detected": cheating_detected,
        "total_detections": len(detections)
    }


# -------------------------------------------------------
# VIDEO PROCESSING
# -------------------------------------------------------

def process_video(input_path, output_path):

    import subprocess

    # --------------------------------------------------
    # OPEN INPUT VIDEO
    # --------------------------------------------------

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise Exception("Could not open uploaded video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("\n-----------------------------------")
    print("Starting video analysis")
    print("-----------------------------------")
    print("Resolution:", width, "x", height)
    print("FPS:", fps)
    print("Total frames:", total_frames)


    # --------------------------------------------------
    # TEMPORARY OUTPUT
    # --------------------------------------------------

    # OpenCV will first create an mp4v video.
    # FFmpeg will later convert it to H.264.

    temp_output = output_path.replace(
        ".mp4",
        "_temp.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        temp_output,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise Exception(
            "Could not create temporary output video."
        )


    # --------------------------------------------------
    # ANALYSIS VARIABLES
    # --------------------------------------------------

    frame_number = 0

    suspicious_frames = 0

    all_detections = []

    suspicious_events = []


    # --------------------------------------------------
    # PROCESS VIDEO FRAME BY FRAME
    # --------------------------------------------------

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1


        # ----------------------------------------------
        # RUN YOLO
        # ----------------------------------------------

        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        result = results[0]


        # ----------------------------------------------
        # ANALYSE DETECTIONS
        # ----------------------------------------------

        detections, cheating_detected = analyse_results(
            results
        )


        if cheating_detected:
            suspicious_frames += 1


        # Current video timestamp
        current_time = frame_number / fps


        # Store detections for this frame
        if detections:

            all_detections.append({

                "frame": frame_number,

                "time": round(
                    current_time,
                    2
                ),

                "detections": detections
            })


        # ----------------------------------------------
        # NORMAL YOLO ANNOTATION
        # ----------------------------------------------

        annotated_frame = result.plot()


        # Make sure frame dimensions are correct
        if (
            annotated_frame.shape[1] != width
            or annotated_frame.shape[0] != height
        ):

            annotated_frame = cv2.resize(
                annotated_frame,
                (width, height)
            )


        # ----------------------------------------------
        # CIRCLE SUSPICIOUS DETECTIONS
        # ----------------------------------------------

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(
                    box.cls[0]
                )

                confidence = float(
                    box.conf[0]
                )

                class_name = model.names[
                    class_id
                ]


                # --------------------------------------
                # ONLY PROCESS SUSPICIOUS CLASSES
                # --------------------------------------

                if (
                    class_name in CHEATING_CLASSES
                    and
                    confidence >= CONFIDENCE_THRESHOLD
                ):

                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )


                    # ----------------------------------
                    # CALCULATE CENTER
                    # ----------------------------------

                    center_x = (
                        x1 + x2
                    ) // 2

                    center_y = (
                        y1 + y2
                    ) // 2


                    # ----------------------------------
                    # CALCULATE SIZE
                    # ----------------------------------

                    box_width = (
                        x2 - x1
                    )

                    box_height = (
                        y2 - y1
                    )


                    # Make ellipse larger than
                    # YOLO bounding box
                    radius_x = max(
                        box_width // 2 + 30,
                        40
                    )

                    radius_y = max(
                        box_height // 2 + 30,
                        40
                    )


                    # ----------------------------------
                    # DRAW RED ELLIPSE
                    # ----------------------------------

                    cv2.ellipse(
                        annotated_frame,

                        (
                            center_x,
                            center_y
                        ),

                        (
                            radius_x,
                            radius_y
                        ),

                        0,
                        0,
                        360,

                        (0, 0, 255),

                        5
                    )


                    # ----------------------------------
                    # LABEL
                    # ----------------------------------

                    label = (
                        f"SUSPICIOUS: "
                        f"{class_name.upper()} "
                        f"{confidence * 100:.1f}%"
                    )


                    # Position label above object
                    label_y = max(
                        y1 - 20,
                        30
                    )


                    cv2.putText(
                        annotated_frame,

                        label,

                        (
                            max(x1, 10),
                            label_y
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.7,

                        (0, 0, 255),

                        2,

                        cv2.LINE_AA
                    )


                    # ----------------------------------
                    # STORE EVENT
                    # ----------------------------------

                    suspicious_events.append({

                        "frame": frame_number,

                        "time": round(
                            current_time,
                            2
                        ),

                        "class": class_name,

                        "confidence": round(
                            confidence,
                            3
                        ),

                        "box": {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2
                        }
                    })


        # ----------------------------------------------
        # WARNING BANNER
        # ----------------------------------------------

        if cheating_detected:

            warning_text = (
                "SUSPICIOUS ACTIVITY DETECTED"
            )


            # Background rectangle
            cv2.rectangle(
                annotated_frame,

                (15, 15),

                (570, 70),

                (0, 0, 0),

                -1
            )


            # Warning text
            cv2.putText(
                annotated_frame,

                warning_text,

                (30, 52),

                cv2.FONT_HERSHEY_SIMPLEX,

                1,

                (0, 0, 255),

                3,

                cv2.LINE_AA
            )


        # ----------------------------------------------
        # TIMESTAMP
        # ----------------------------------------------

        minutes = int(
            current_time // 60
        )

        seconds = int(
            current_time % 60
        )


        timestamp_text = (
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )


        cv2.putText(
            annotated_frame,

            timestamp_text,

            (
                20,
                height - 20
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2,

            cv2.LINE_AA
        )


        # ----------------------------------------------
        # WRITE FRAME
        # ----------------------------------------------

        writer.write(
            annotated_frame
        )


        # ----------------------------------------------
        # TERMINAL PROGRESS
        # ----------------------------------------------

        if frame_number % 30 == 0:

            if total_frames > 0:

                progress = (
                    frame_number
                    / total_frames
                ) * 100

                print(
                    f"Processing: "
                    f"{progress:.1f}% "
                    f"({frame_number}/"
                    f"{total_frames})"
                )

            else:

                print(
                    "Processed frames:",
                    frame_number
                )


    # --------------------------------------------------
    # RELEASE VIDEO
    # --------------------------------------------------

    cap.release()

    writer.release()


    print("\nYOLO processing complete.")

    print(
        "Frames processed:",
        frame_number
    )

    print(
        "Suspicious frames:",
        suspicious_frames
    )

    print(
        "Suspicious detections:",
        len(suspicious_events)
    )


    # --------------------------------------------------
    # CHECK TEMP VIDEO
    # --------------------------------------------------

    if not os.path.exists(temp_output):

        raise Exception(
            "Temporary processed video "
            "was not created."
        )


    if os.path.getsize(temp_output) == 0:

        raise Exception(
            "Temporary processed video "
            "is empty."
        )


    # --------------------------------------------------
    # CONVERT TO H.264 USING FFMPEG
    # --------------------------------------------------

    print("\nConverting video to browser-compatible H.264...")


    command = [

        "ffmpeg",

        "-y",

        "-i",
        temp_output,

        # H.264
        "-c:v",
        "libx264",

        # Encoding speed
        "-preset",
        "fast",

        # Video quality
        "-crf",
        "23",

        # Browser-compatible pixel format
        "-pix_fmt",
        "yuv420p",

        # Allows browser to start video quickly
        "-movflags",
        "+faststart",

        # Remove audio because processed video
        # currently contains no audio
        "-an",

        output_path
    ]


    try:

        process = subprocess.run(

            command,

            stdout=subprocess.PIPE,

            stderr=subprocess.PIPE,

            text=True
        )


        if process.returncode != 0:

            print(
                "FFmpeg ERROR:"
            )

            print(
                process.stderr
            )

            raise Exception(
                "FFmpeg failed while "
                "converting processed video."
            )


    except FileNotFoundError:

        raise Exception(
            "FFmpeg is not installed. "
            "Install it using: brew install ffmpeg"
        )


    # --------------------------------------------------
    # VERIFY FINAL VIDEO
    # --------------------------------------------------

    if not os.path.exists(output_path):

        raise Exception(
            "Final H.264 video "
            "was not created."
        )


    if os.path.getsize(output_path) == 0:

        raise Exception(
            "Final H.264 video is empty."
        )


    print(
        "Browser-compatible video created:"
    )

    print(
        output_path
    )


    # --------------------------------------------------
    # DELETE TEMP VIDEO
    # --------------------------------------------------

    try:

        if os.path.exists(temp_output):

            os.remove(
                temp_output
            )

            print(
                "Temporary video deleted."
            )

    except Exception as e:

        print(
            "Could not delete "
            "temporary video:",
            e
        )


    # --------------------------------------------------
    # RETURN ANALYSIS
    # --------------------------------------------------

    return {

        "frames_processed":
            frame_number,

        "suspicious_frames":
            suspicious_frames,

        "cheating_detected":
            suspicious_frames > 0,

        "total_suspicious_detections":
            len(suspicious_events),

        "events":
            all_detections,

        "suspicious_events":
            suspicious_events
    }

    import subprocess

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise Exception("Could not open uploaded video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    # Temporary OpenCV output
    temp_output = output_path.replace(".mp4", "_temp.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        temp_output,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise Exception("Could not create output video.")

    frame_number = 0
    all_detections = []
    suspicious_frames = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        detections, cheating_detected = analyse_results(results)

        if cheating_detected:
            suspicious_frames += 1

        if detections:

            all_detections.append({
                "frame": frame_number,
                "time": round(frame_number / fps, 2),
                "detections": detections
            })

        # Get YOLO annotated frame
        annotated_frame = results[0].plot()

        # Make absolutely sure output size matches VideoWriter size
        if (
            annotated_frame.shape[1] != width
            or annotated_frame.shape[0] != height
        ):
            annotated_frame = cv2.resize(
                annotated_frame,
                (width, height)
            )

        if cheating_detected:

            cv2.putText(
                annotated_frame,
                "SUSPICIOUS ACTIVITY DETECTED",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

        writer.write(annotated_frame)

    cap.release()
    writer.release()

    print(f"Processed {frame_number} frames.")
    print("Temporary video:", temp_output)

    # --------------------------------------------------
    # Convert OpenCV MP4 to browser-compatible H.264
    # --------------------------------------------------

    command = [
        "ffmpeg",
        "-y",

        "-i",
        temp_output,

        "-c:v",
        "libx264",

        "-preset",
        "fast",

        "-crf",
        "23",

        "-pix_fmt",
        "yuv420p",

        # Important for browser streaming
        "-movflags",
        "+faststart",

        output_path
    ]

    try:

        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

    except subprocess.CalledProcessError as e:

        print(e.stderr.decode())

        raise Exception(
            "FFmpeg failed while converting processed video."
        )

    # Remove temporary mp4v file
    if os.path.exists(temp_output):
        os.remove(temp_output)

    print("Browser-compatible video created:")
    print(output_path)

    return {
        "frames_processed": frame_number,
        "suspicious_frames": suspicious_frames,
        "cheating_detected": suspicious_frames > 0,
        "events": all_detections
    }

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise Exception("Could not open uploaded video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    frame_number = 0

    all_detections = []

    suspicious_frames = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        detections, cheating_detected = analyse_results(results)

        if cheating_detected:
            suspicious_frames += 1

        if detections:

            all_detections.append({
                "frame": frame_number,
                "time": round(frame_number / fps, 2),
                "detections": detections
            })

        annotated_frame = results[0].plot()

        # Add status text
        if cheating_detected:

            cv2.putText(
                annotated_frame,
                "SUSPICIOUS ACTIVITY DETECTED",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

        writer.write(annotated_frame)

    cap.release()
    writer.release()

    return {
        "frames_processed": frame_number,
        "suspicious_frames": suspicious_frames,
        "cheating_detected": suspicious_frames > 0,
        "events": all_detections
    }


# -------------------------------------------------------
# ROUTES
# -------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    if "file" not in request.files:

        return jsonify({
            "success": False,
            "error": "No file uploaded."
        }), 400

    file = request.files["file"]

    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "No file selected."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "success": False,
            "error": "Unsupported file format."
        }), 400

    try:

        original_filename = secure_filename(file.filename)

        unique_id = str(uuid.uuid4())

        extension = get_extension(original_filename)

        file_type = determine_file_type(original_filename)

        upload_filename = f"{unique_id}.{extension}"

        input_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            upload_filename
        )

        file.save(input_path)

        # ------------------------------------------------
        # IMAGE
        # ------------------------------------------------

        if file_type == "image":

            result_filename = f"{unique_id}_result.jpg"

            output_path = os.path.join(
                app.config["RESULT_FOLDER"],
                result_filename
            )

            analysis = process_image(
                input_path,
                output_path
            )

            return jsonify({
                "success": True,
                "type": "image",
                "original": "/" + input_path.replace("\\", "/"),
                "result": "/" + output_path.replace("\\", "/"),
                "analysis": analysis
            })

        # ------------------------------------------------
        # VIDEO
        # ------------------------------------------------

        elif file_type == "video":

            result_filename = f"{unique_id}_result.mp4"

            output_path = os.path.join(
                app.config["RESULT_FOLDER"],
                result_filename
            )

            analysis = process_video(
                input_path,
                output_path
            )

            return jsonify({
                "success": True,
                "type": "video",
                "original": "/" + input_path.replace("\\", "/"),
                "result": "/" + output_path.replace("\\", "/"),
                "analysis": analysis
            })

    except Exception as e:

        print("ERROR:", str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# -------------------------------------------------------
# RUN SERVER
# -------------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=True
    )