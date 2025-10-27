import os
import numpy as np
import cv2
import scipy.io as sio
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# Paths to dataset
img_dir = "E:/neha/dataset/part_A_final/train_data/images"
gt_dir = "E:/neha/dataset/part_A_final/train_data/ground_truth"

# Function to load images and count labels
def load_data(img_dir, gt_dir, max_samples=300):
    X, y = [], []
    img_files = os.listdir(img_dir)[:max_samples]
    for file in img_files:
        if not file.endswith(".jpg"):
            continue
        img_path = os.path.join(img_dir, file)
        gt_path = os.path.join(gt_dir, "GT_" + file.replace(".jpg", ".mat"))

        # Read image
        img = cv2.imread(img_path)
        img = cv2.resize(img, (128, 128))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img / 255.0

        # Read crowd count from .mat file
        mat = sio.loadmat(gt_path)
        ann_points = mat["image_info"][0][0][0][0][0]
        count = len(ann_points)

        X.append(img)
        y.append(count)
    return np.array(X), np.array(y)

print("Loading data...")
X, y = load_data(img_dir, gt_dir)
X = np.expand_dims(X, -1)

print("Training samples:", len(X))

# Build a small CNN for crowd density regression
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1)
])

model.compile(optimizer=Adam(1e-4), loss='mse', metrics=['mae'])

# Train model
history = model.fit(X, y, validation_split=0.2, epochs=15, batch_size=8)

# Save model
model.save("crowd_density_model.h5")



# Plot loss curve
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.title('Training Loss Curve')
plt.show()