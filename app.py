from flask import Flask, render_template, request
import torch
import cv2
import os
import easyocr

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

# Load OCR reader
reader = easyocr.Reader(['en'], gpu=False)

@app.route("/", methods=["GET", "POST"])
def index():
    image_path = None
    plate_text = "Not detected"
    confidence = 0

    if request.method == "POST":
        file = request.files["image"]
        if file:
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(img_path)

            # Detection
            results = model(img_path)
            detections = results.xyxy[0]

            img = cv2.imread(img_path)

            for det in detections:
                x1, y1, x2, y2, conf, cls = det.tolist()
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                # Draw box
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(img, f"{conf:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                plate_crop = img[y1:y2, x1:x2]

                # OCR
                text_result = reader.readtext(plate_crop)
                if text_result:
                    plate_text = text_result[0][1]

                confidence = round(conf * 100, 2)
                break

            output_path = "static/output.jpg"
            cv2.imwrite(output_path, img)
            image_path = output_path

    return render_template(
        "index.html",
        image_path=image_path,
        plate_text=plate_text,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)
