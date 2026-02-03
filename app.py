import os
import uuid
import cv2
from flask import Flask, request, render_template
from ultralytics import YOLO
import easyocr

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'

reader = easyocr.Reader(['en'])
model = YOLO("C:/Users/darab/OneDrive/Desktop/dim_reader_final/runs/detect/dimension-detector/weights/best.pt")

@app.route('/', methods=['GET', 'POST'])
def index():
    dimensions = []
    original_image = None
    result_image = None

    if request.method == 'POST':
        file = request.files['image']
        if file:
            filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            results = model.predict(source=filepath, save=False, conf=0.25)

            result_img = results[0].plot()
            result_path = os.path.join(RESULT_FOLDER, filename)
            cv2.imwrite(result_path, result_img)

            image = cv2.imread(filepath)
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi = image[y1:y2, x1:x2]
                ocr_result = reader.readtext(roi)
                for result in ocr_result:
                    text = result[1]
                    dimensions.append(text)


            original_image = filepath
            result_image = result_path

    return render_template('index.html',
                           original_image=original_image,
                           result_image=result_image,
                           dimensions=dimensions)

if __name__ == '__main__':
    app.run(debug=True)
