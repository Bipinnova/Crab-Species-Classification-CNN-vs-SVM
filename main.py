import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import tkinter as tk
from tkinter import filedialog
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image


# =====================================================
# DATASET PATH
# =====================================================

DATASET_PATH = r"J:\03_Project\09_Crab_Species_Classification_CNN_SVM\Crab_Data"


# =====================================================
# CNN MODEL
# =====================================================

def train_cnn():

    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2
    )

    train_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(64, 64),
        batch_size=32,
        class_mode="categorical",
        subset="training"
    )

    validation_generator = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(64, 64),
        batch_size=32,
        class_mode="categorical",
        subset="validation"
    )

    model = Sequential([
        Conv2D(32, (3, 3), activation="relu",
               input_shape=(64, 64, 3)),
        MaxPooling2D(2, 2),

        Flatten(),

        Dense(128, activation="relu"),

        Dense(
            train_generator.num_classes,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        train_generator,
        epochs=12,
        validation_data=validation_generator
    )

    cnn_accuracy = max(history.history["val_accuracy"])

    model.save("crab_model.h5")

    print(f"\nCNN Accuracy : {cnn_accuracy:.4f}")

    return cnn_accuracy


# =====================================================
# FEATURE EXTRACTION USING VGG16
# =====================================================

def extract_features(image_path, feature_extractor):

    img = load_img(image_path, target_size=(224, 224))

    img_array = img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)

    features = feature_extractor.predict(
        img_array,
        verbose=0
    )

    return features.flatten()


# =====================================================
# SVM MODEL
# =====================================================

def train_svm():

    feature_extractor = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    data = []
    labels = []

    classes = os.listdir(DATASET_PATH)

    for class_name in classes:

        class_path = os.path.join(
            DATASET_PATH,
            class_name
        )

        if not os.path.isdir(class_path):
            continue

        for image_file in os.listdir(class_path):

            image_path = os.path.join(
                class_path,
                image_file
            )

            try:

                features = extract_features(
                    image_path,
                    feature_extractor
                )

                data.append(features)
                labels.append(class_name)

            except:
                pass

    data = np.array(data)
    labels = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=0.20,
        random_state=42
    )

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(y_train)
    y_test_encoded = encoder.transform(y_test)

    svm = SVC(
        kernel="linear",
        C=1.0
    )

    svm.fit(X_train, y_train)

    predictions = svm.predict(X_test)

    accuracy = accuracy_score(
        y_test_encoded,
        predictions
    )

    print(f"SVM Accuracy : {accuracy:.4f}")

    return accuracy


# =====================================================
# ACCURACY COMPARISON
# =====================================================

def compare_models(svm_accuracy, cnn_accuracy):

    models = ["SVM", "CNN"]

    accuracies = [
        svm_accuracy,
        cnn_accuracy
    ]

    plt.figure(figsize=(6, 5))

    plt.bar(
        models,
        accuracies
    )

    plt.xlabel("Models")
    plt.ylabel("Accuracy")

    plt.title(
        "Crab Species Classification\nSVM vs CNN"
    )

    plt.ylim(0, 1)

    plt.savefig(
        "accuracy_comparison.png"
    )

    plt.show()



def upload_and_predict():

    root = tk.Tk()
    root.withdraw()

    image_path = filedialog.askopenfilename(
        title="Select Crab Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not image_path:
        return

    # Load Original Image
    original_img = Image.open(image_path)

    # Load model
    model = load_model("crab_model.h5")

    class_labels = {
        0: "Callinectes sapidus",
        1: "king crab",
        2: "sally lightfoot crab"
    }

    # Create resized image ONLY for prediction
    predict_img = original_img.resize((64, 64))

    img_array = np.array(predict_img)

    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    # Display ORIGINAL image
    plt.figure(figsize=(8, 8))

    plt.imshow(original_img)

    plt.title(
        f"Species: {class_labels[predicted_class]}\n"
        f"Confidence: {confidence:.2f}%"
    )

    plt.axis("off")

    plt.show()

    print("\n========== RESULT ==========")
    print(f"Species    : {class_labels[predicted_class]}")
    print(f"Confidence : {confidence:.2f}%")

# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    print("\nTraining CNN Model...")
    cnn_accuracy = train_cnn()

    print("\nTraining SVM Model...")
    svm_accuracy = train_svm()

    print("\nComparing Models...")
    compare_models(
        svm_accuracy,
        cnn_accuracy
    )

    print("\nCNN model saved as crab_model.h5")

    print("\nSelect a crab image for prediction...")
    upload_and_predict()