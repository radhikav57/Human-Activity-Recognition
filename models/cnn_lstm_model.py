from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, LSTM, Dense, Dropout

def build_model(num_classes, seq_length=20):

    model = Sequential()

    model.add(TimeDistributed(
        Conv2D(32, (3,3), activation='relu'),
        input_shape=(seq_length, 112, 112, 3)   # Updated size
    ))
    model.add(TimeDistributed(MaxPooling2D(2,2)))

    model.add(TimeDistributed(Conv2D(64, (3,3), activation='relu')))
    model.add(TimeDistributed(MaxPooling2D(2,2)))

    model.add(TimeDistributed(Flatten()))

    model.add(LSTM(128))
    model.add(Dropout(0.5))

    model.add(Dense(64, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
