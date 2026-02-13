# Human Activity Recognition using CNN + LSTM

## 📌 Project Overview

This project performs **Human Activity Recognition** using a Deep Learning model built with:

* Convolutional Neural Network (CNN) – for spatial feature extraction
* Long Short-Term Memory (LSTM) – for temporal sequence learning

The model is trained on selected classes from the **UCF101 dataset**.

---

## 🎯 Features

* Extracts frames from videos (5000 images per class)
* Trains CNN + LSTM model
* Saves trained model as `.h5`
* Real-time webcam action prediction

---

## 📂 Project Structure

```
Human-Activity-Recognition/
│
├── dataset/
│   ├── raw_videos/
│   └── extracted_frames/
│
├── utils/
│   ├── frame_extractor.py
│   └── data_loader.py
│
├── models/
│   └── cnn_lstm_model.py
│
├── train.py
├── predict_live.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

* Dataset: UCF101
* Selected Classes: 7
* Images per class: 5000
* Total Images: 35,000
* Sequence Length: 20 frames

---

## ⚙️ Installation

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Place UCF101 videos inside:

```
dataset/raw_videos/
```

---

## ▶️ How to Run

### Step 1: Extract Frames

```
python utils/frame_extractor.py
```

### Step 2: Train Model

```
python train.py
```

Model file created:

```
cnn_lstm_model.h5
```

### Step 3: Run Live Prediction

```
python predict_live.py
```

Press **Q** to quit webcam.

---

## 🧠 Model Architecture

* TimeDistributed Conv2D
* MaxPooling
* Flatten
* LSTM Layer
* Dense Layer (Softmax Output)

---

## 📈 Output

* Training accuracy
* Validation accuracy
* Accuracy graph
* Saved trained model
* Real-time webcam prediction






