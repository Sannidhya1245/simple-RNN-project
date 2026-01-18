import numpy as np
from tensorflow.keras.datasets import imdb

# -------------------------
# Load Dataset
# -------------------------
max_features = 1000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_features)

print(f"Training data: {len(X_train)}, Training labels: {len(y_train)}")
print(f"Testing data: {len(X_test)}, Testing labels: {len(y_test)}")

# Combine and resplit (80-20)
X = np.concatenate((X_train, X_test), axis=0)
y = np.concatenate((y_train, y_test), axis=0)

split_index = int(0.8 * len(X))
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# -------------------------
# Padding Sequences
# -------------------------
from tensorflow.keras.preprocessing import sequence

max_len = 200
X_train = sequence.pad_sequences(X_train, maxlen=max_len)
X_test = sequence.pad_sequences(X_test, maxlen=max_len)

print("Input shape:", X_train.shape)

# -------------------------
# Build LSTM Model
# -------------------------
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential()
model.add(Embedding(input_dim=max_features, output_dim=128, input_length=max_len))
model.add(LSTM(128))                     # ✅ LSTM instead of SimpleRNN
model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------
# Training with EarlyStopping
# -------------------------
from tensorflow.keras.callbacks import EarlyStopping

earlystopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    callbacks=[earlystopping]
)

# -------------------------
# Plot Accuracy & Loss
# -------------------------
import matplotlib.pyplot as plt

accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(1, len(accuracy) + 1)

plt.figure(figsize=(7,4))
plt.plot(epochs, accuracy, marker='o', label='Training Accuracy')
plt.plot(epochs, val_accuracy, marker='s', label='Validation Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(7,4))
plt.plot(epochs, loss, marker='o', label='Training Loss')
plt.plot(epochs, val_loss, marker='s', label='Validation Loss')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------
# Save & Load Model
# -------------------------
model.save("lstm_imdb.h5")

from tensorflow.keras.models import load_model
model = load_model("lstm_imdb.h5")

# -------------------------
# Evaluate Model
# -------------------------
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {test_loss}")
print(f"Test Accuracy: {test_accuracy}")

# -------------------------
# Prediction on Sample Review
# -------------------------
sample_review = X_test[1]
prediction = model.predict(sample_review.reshape(1, -1))

sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
print("Predicted Sentiment:", sentiment)
print("Actual Label:", "Positive" if y_test[1] == 1 else "Negative")
