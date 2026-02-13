import os
import cv2
import numpy as np

SEQ_LENGTH = 20
IMG_SIZE = 112   # Reduced from 224 → 112

def load_data(dataset_path):

    X = []
    y = []

    class_labels = sorted(os.listdir(dataset_path))

    for label_index, class_name in enumerate(class_labels):

        class_folder = os.path.join(dataset_path, class_name)
        images = sorted(os.listdir(class_folder))

        frames = []

        for img_name in images:
            img_path = os.path.join(class_folder, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Convert to float32 (VERY IMPORTANT)
            img = img.astype('float32') / 255.0

            frames.append(img)

        # Create sequences of 20 frames
        for i in range(0, len(frames) - SEQ_LENGTH, SEQ_LENGTH):
            X.append(frames[i:i+SEQ_LENGTH])
            y.append(label_index)

    return np.array(X, dtype=np.float32), np.array(y), class_labels

