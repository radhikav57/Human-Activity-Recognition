from utils.data_loader import load_data
from models.cnn_lstm_model import build_model
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint
import matplotlib.pyplot as plt

DATASET_PATH = "dataset/extracted_frames"

print("Loading data...")
X, y, class_labels = load_data(DATASET_PATH)

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Building model...")
model = build_model(num_classes=len(class_labels))

checkpoint = ModelCheckpoint(
    "cnn_lstm_model.h5",
    save_best_only=True,
    monitor="val_accuracy",
    mode="max"
)

print("Training model...")
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=2,   # Reduced batch size
    validation_data=(X_test, y_test),
    callbacks=[checkpoint]
)

print("Training completed!")

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(['Train', 'Validation'])
plt.title("Model Accuracy")
plt.show()

