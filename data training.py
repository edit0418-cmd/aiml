
import os
import numpy as np
import cv2
from tensorflow.keras.utils import to_categorical

from keras.layers import Input, Dense
from keras.models import Model

# ---------------- INITIALIZATION ---------------- #
is_init = False

size = -1

label = []
dictionary = {}
c = 0

# ---------------- LOAD .NPY FILES ---------------- #
for i in os.listdir():
    if i.endswith(".npy") and i != "labels.npy":

        if not is_init:
            is_init = True
            X = np.load(i)
            size = X.shape[0]
            y = np.array([i.split('.')[0]] * size).reshape(-1, 1)
        else:
            X = np.concatenate((X, np.load(i)))
            y = np.concatenate(
                (y, np.array([i.split('.')[0]] * size).reshape(-1, 1))
            )

        label.append(i.split('.')[0])
        dictionary[i.split('.')[0]] = c
        c += 1

# ---------------- LABEL ENCODING ---------------- #
for i in range(y.shape[0]):
    y[i, 0] = dictionary[y[i, 0]]

y = np.array(y, dtype="int32")
y = to_categorical(y)

# ---------------- SHUFFLE DATA ---------------- #
X_new = X.copy()
y_new = y.copy()

cnt = np.arange(X.shape[0])
np.random.shuffle(cnt)

for index, i in enumerate(cnt):
    X_new[index] = X[i]
    y_new[index] = y[i]

# ---------------- MODEL ---------------- #
print("X shape:", X_new.shape)
print("y shape:", y_new.shape)

ip = Input(shape=(X_new.shape[1],))  # ✅ FIXED HERE

m = Dense(128, activation="tanh")(ip)
m = Dense(64, activation="tanh")(m)

op = Dense(y_new.shape[1], activation="softmax")(m)

model = Model(inputs=ip, outputs=op)

model.compile(
    optimizer="rmsprop",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------------- TRAIN ---------------- #
model.fit(X_new, y_new, epochs=80, batch_size=32)

# ---------------- SAVE ---------------- #
model.save("model2.h5")
np.save("labels2.npy", np.array(label))

print("✅ Model and labels saved successfully")
