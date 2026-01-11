import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

cnn_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze CNN layers
cnn_model.trainable = False

print("✅ MobileNetV2 loaded")

def extract_features(video_frames, model):
    features = []
    for frame in video_frames:
        frame = np.expand_dims(frame, axis=0)
        frame = preprocess_input(frame)
        feature = model.predict(frame, verbose=0)
        feature = feature.flatten()
        features.append(feature)
    return np.array(features)

X = np.load("X_frames.npy")
y = np.load("y_labels.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)

feature_sequences = []

for i in range(len(X)):
    video_features = extract_features(X[i], cnn_model)
    feature_sequences.append(video_features)
    print(f"Processed video {i+1}/{len(X)}")

X_features = np.array(feature_sequences)

print("✅ Feature shape:", X_features.shape)
