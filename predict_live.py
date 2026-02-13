import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

model = load_model("cnn_lstm_model.h5")

SEQ_LENGTH = 20
IMG_SIZE = 112

DATASET_PATH = "dataset/extracted_frames"
class_labels = sorted(os.listdir(DATASET_PATH))

cap = cv2.VideoCapture(0)
frames = []

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype("float32") / 255.0

    frames.append(normalized)

    if len(frames) == SEQ_LENGTH:

        input_data = np.expand_dims(frames, axis=0)

        prediction = model.predict(input_data, verbose=0)
        predicted_class = class_labels[np.argmax(prediction)]

        frames = []

        cv2.putText(frame, predicted_class,
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

    cv2.imshow("Live Action Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


