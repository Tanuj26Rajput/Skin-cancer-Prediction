import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from matplotlib import pyplot as plt
from tensorflow.keras.layers import Conv2D, MaxPool2D, BatchNormalization, Dense, Flatten, InputLayer, Dropout, GlobalAvgPool2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing import image
import numpy as np

dataset_path = "C:\\Users\\Tanuj Rajput\\OneDrive\\Desktop\\tanujkaggle\\3\\Skin_Data"

train_dataset = image_dataset_from_directory(
    dataset_path + "/Training",
    image_size = (224, 224),
    batch_size = 32,
    label_mode = 'binary',
    shuffle = True
)

test_dataset = image_dataset_from_directory(
    dataset_path + "/Testing",
    image_size = (224, 224),
    batch_size = 32,
    label_mode = 'binary',
    shuffle = False
)

model = Sequential([
    InputLayer(input_shape=(224, 224, 3)),
    Conv2D(filters=6, kernel_size=3, strides=1, padding='valid', activation='relu'),
    BatchNormalization(),
    MaxPool2D(pool_size=2, strides=2),

    Conv2D(filters=16, kernel_size=3, strides=1, padding='valid', activation='relu'),
    BatchNormalization(),
    MaxPool2D(pool_size=2, strides=2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.3),
    BatchNormalization(),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss=BinaryCrossentropy(),
              metrices=['accuracy'])
model.summary()

history = model.fit(train_dataset, validation_data=test_dataset, epochs=10)

test_loss, test_acc = model.evaluate(test_dataset)
print(f"Test accuracy: {test_acc*100:2f}%")

class_labels = ["Non_Cancer", "Cancer"]

def predict_cancer_or_not(model, image_path):
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array)[0][0]

    prediction = model.predict(img_array)[0][0]
    label = class_labels[int(prediction > 0.5)]

    print(f"predicted: {label} (confidence: {prediction*100:2f}%)")
    return label

image_path = "C:\\Users\\Tanuj Rajput\\OneDrive\\Desktop\\tanujkaggle\\3\\Skin_Data\\Testing\\Cancer\\2535-3q1.JPG"
predict_cancer_or_not(model, image_path)