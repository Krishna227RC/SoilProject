import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Image size
IMG_SIZE = (128, 128)

# Data generators for training and validation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2   # 20% images for validation
)

train_data = datagen.flow_from_directory(
    'train_data',
    target_size=IMG_SIZE,
    batch_size=32,
    subset='training'
)

val_data = datagen.flow_from_directory(
    'train_data',
    target_size=IMG_SIZE,
    batch_size=32,
    subset='validation'
)

# CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(train_data, validation_data=val_data, epochs=10)

# Save the trained model
model.save('soil_model.h5')
print("✅ Model trained and saved as soil_model.h5")
