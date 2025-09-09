import os
import uuid
import argparse
import cv2
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

# Reuse your existing code
from main import main as detect_video, localization
from classification import training

# ---------- Flask & paths ----------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.static_folder = 'static'
OUTPUT_DIR = os.path.join(app.static_folder, 'outputs')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def to_web_path(p: str) -> str:
    """Convert OS paths (\\) to web paths (/) for URLs."""
    return p.replace('\\', '/')

# Train SVM once (faster requests)
MODEL = training()

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v'}
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}

# --- Routes -------------------------------------------------------------------

@app.route('/')
@app.route('/upload')  # optional alias so /upload also works
def upload_page():
    return render_template('upload.html')

def process_single_image(img_path, min_size_components=300, similarity=0.65):
    # Disable any OpenCV GUI windows
    cv2.imshow = lambda *args, **kwargs: None

    frame = cv2.imread(img_path)
    if frame is None:
        raise ValueError("Failed to read the uploaded image.")

    coord, vis_img, sign_type, text = localization(
        frame, min_size_components, similarity, MODEL, 0, None
    )

    # Save processed image under static/outputs with a unique name
    out_name = f"output_{uuid.uuid4().hex}.png"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    cv2.imwrite(out_path, vis_img)

    # Return web path and predicted text label (if any)
    web_path = to_web_path(os.path.join('outputs', out_name))
    label = text or "No sign detected"
    return web_path, label

@app.route('/process', methods=['POST'])
def process_file():
    if 'file' not in request.files:
        return "No file uploaded.", 400

    file = request.files['file']
    if file.filename == '':
        return "No file selected.", 400

    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)

    # IMAGE
    if ext in IMAGE_EXTS:
        rel_path, label = process_single_image(upload_path, 300, 0.65)
        return render_template('result.html',
                               kind='image',
                               filepath=rel_path,
                               label=label)

    # VIDEO
    if ext in VIDEO_EXTS:
        # Silence any OpenCV windows in your main loop too
        cv2.imshow = lambda *args, **kwargs: None

        args = argparse.Namespace(
            file_name=upload_path,
            min_size_components=300,
            similitary_contour_with_circle=0.65
        )
        detect_video(args)  # creates output.avi in project root

        # Move to static/outputs with a unique filename
        out_name = f"output_{uuid.uuid4().hex}.avi"
        dest = os.path.join(OUTPUT_DIR, out_name)
        if os.path.exists('output.avi'):
            os.replace('output.avi', dest)
        else:
            return "Processing failed: output.avi not found.", 500

        web_path = to_web_path(os.path.join('outputs', out_name))
        # We don’t have a single label for the whole video; you can add a summary later
        return render_template('result.html',
                               kind='video',
                               filepath=web_path,
                               label="Processed video")

    return "Unsupported file type. Please upload an image (png/jpg) or a video (mp4/avi).", 400

# ------------------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)
