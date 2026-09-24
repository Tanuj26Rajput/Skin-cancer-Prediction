# SKIN CANCER PREDICTION USING CONVOLUTIONAL NEURAL NETWORKS

### A Project Synopsis

Submitted in partial fulfilment of the requirements for the course

**Artificial Intelligence**

---

**Submitted by:**
Name: ______________________________
Roll No.: ______________________________
Class / Semester: ______________________________
Program: ______________________________

**Under the Guidance of:**
Guide Name: ______________________________
Designation: ______________________________

**Institution:**
______________________________________________
Department of ______________________________
Academic Year: ______________________________

---

## Table of Contents

1. Abstract
2. Introduction
3. Problem Statement
4. Objectives
5. Existing System
6. Proposed System
7. Dataset
8. Methodology
9. AI / ML Techniques Used
10. System / Model Architecture
11. Implementation
12. Results and Evaluation
13. Advantages
14. Limitations
15. Future Scope
16. Applications
17. Conclusion
18. References

---

## 1. Abstract

Skin cancer is among the most common forms of cancer worldwide, and early detection significantly improves treatment outcomes. This project explores the application of Artificial Intelligence, specifically Deep Learning through Convolutional Neural Networks (CNNs), to classify dermatological images into two categories: **Cancer** and **Non-Cancer**. The system is built using TensorFlow and Keras, and is trained on a labelled image dataset sourced from Kaggle ("Skin Cancer Binary Classification Dataset"). The workflow covers loading and preprocessing image data, designing a custom CNN architecture, training the network, and evaluating its performance on a held-out test set. The trained model achieved a training accuracy of 100% and a test accuracy of 74.51%, along with a working single-image prediction utility. The project demonstrates a complete, practical pipeline for binary medical image classification and highlights both the promise and the practical limitations (such as overfitting on a small dataset) of applying CNN-based AI models to healthcare-related image analysis tasks.

## 2. Introduction

Artificial Intelligence (AI), and particularly the subfield of Deep Learning, has shown considerable promise in assisting medical diagnosis by automatically learning discriminative visual patterns from medical images. Among various cancer types, skin cancer is particularly suited to image-based AI diagnosis because the affected region is visually inspectable, and lesion images can be captured through standard cameras or dermatoscopic devices.

This project, **Skin Cancer Prediction**, implements a Convolutional Neural Network (CNN)-based binary image classifier that distinguishes between cancerous and non-cancerous skin lesion images. The project is implemented in Python using the TensorFlow/Keras deep learning framework inside a Jupyter Notebook (`Skin_Cancer.ipynb`). It represents a practical, end-to-end demonstration of how supervised deep learning can be applied to a real-world healthcare-adjacent image classification problem — from dataset acquisition and preprocessing to model design, training, evaluation, and inference on new images.

## 3. Problem Statement

Manual visual examination of skin lesions by dermatologists is subjective, time-consuming, and dependent on the expertise of the examining physician. Many regions also lack easy access to specialist dermatologists for early screening. There is a need for an automated, consistent, and rapid tool that can analyse an image of a skin lesion and provide a preliminary indication of whether it is likely to be cancerous, which can act as a decision-support aid.

**The core problem addressed by this project is:**
Given an image of a skin lesion, can a machine learning model automatically and accurately classify it as "Cancer" or "Non-Cancer"?

## 4. Objectives

The objectives of this project are:

1. To acquire and organize a labelled dataset of skin lesion images for binary classification (Cancer vs Non-Cancer).
2. To preprocess the image data (resizing, batching, normalization) so that it can be consumed by a deep learning model.
3. To design and implement a Convolutional Neural Network architecture suitable for binary image classification.
4. To train the CNN model on the training dataset and validate it on a separate test dataset.
5. To evaluate the trained model's performance using standard classification metrics (accuracy and loss).
6. To build a simple inference function that can take a new, unseen skin lesion image and predict its class with an associated confidence score.
7. To critically analyse the model's behaviour, including signs of overfitting, and identify scope for future improvement.

## 5. Existing System

Traditionally, skin lesion assessment is performed through:

- **Manual visual inspection** by dermatologists using the naked eye or a dermatoscope, relying on qualitative rules such as the ABCDE rule (Asymmetry, Border, Colour, Diameter, Evolving).
- **Biopsy and histopathological examination**, which is definitive but invasive, time-consuming, and requires laboratory infrastructure.
- **Rule-based or classical image-processing systems**, which rely on hand-crafted features (colour histograms, texture descriptors, edge detection) followed by conventional classifiers such as Support Vector Machines. These systems require significant manual feature engineering and generally do not generalize well across varied lesion appearances, lighting conditions, and skin tones.

These existing approaches are either resource-intensive (biopsy), subjective (manual inspection), or limited in generalization (classical hand-crafted feature pipelines), motivating the use of deep learning-based automated feature extraction.

## 6. Proposed System

The proposed system replaces manual feature engineering with an end-to-end trainable **Convolutional Neural Network** that automatically learns discriminative visual features directly from raw pixel data of skin lesion images. The proposed pipeline:

1. Loads labelled lesion images directly from a directory structure using `image_dataset_from_directory`.
2. Resizes all images to a uniform size (224 × 224 × 3) and batches them for efficient training.
3. Passes the images through a custom-built CNN consisting of convolutional, batch-normalization, pooling, dense, and dropout layers.
4. Outputs a single probability (via a sigmoid activation) representing the likelihood that the input image belongs to the "Cancer" class.
5. Provides a reusable prediction function that classifies any new image and reports a confidence percentage.

This system requires no manual feature extraction, is trained end-to-end using backpropagation, and can, in principle, be retrained or fine-tuned on larger datasets to improve robustness.

## 7. Dataset

- **Source:** Kaggle dataset — *"Skin Cancer Binary Classification Dataset"* by Kyle Graupe (`kylegraupe/skin-cancer-binary-classification-dataset`), downloaded using the `kagglehub` library.
- **Classes:** 2 (Binary classification) — **Cancer** and **Non_Cancer**.
- **Directory structure:** The dataset is organized into `Training` and `Testing` folders, each containing sub-folders per class (`Cancer`, `Non_Cancer`).

| Split | Number of Images | Number of Classes |
|---|---|---|
| Training | 84 | 2 |
| Testing | 204 | 2 |

- **Image size used:** All images are resized to **224 × 224** pixels with 3 colour channels (RGB) during loading.
- **Batch size:** 32
- **Label mode:** `binary` (single scalar label per image: 0 or 1)

*Note: The training set used in this project is comparatively small (84 images), which is an important factor discussed later under Limitations.*

## 8. Methodology

The overall methodology followed in the notebook (`Skin_Cancer.ipynb`) is as follows:

**Step 1 — Data Acquisition:** The dataset was downloaded from Kaggle using `kagglehub.dataset_download()` and organized locally into `Training` and `Testing` directories under a folder named `Skin_Data`.

**Step 2 — Data Loading and Preprocessing:**
- `tensorflow.keras.preprocessing.image_dataset_from_directory` was used to load images directly from the folder structure into `tf.data.Dataset` objects for both training and testing.
- Images were resized to 224 × 224 pixels.
- Data was batched with a batch size of 32.
- Labels were encoded in `binary` mode, and the training set was shuffled while the test set was kept in order (`shuffle=False`) to allow consistent evaluation.
- For single-image inference, pixel values were additionally normalized to the [0, 1] range by dividing by 255.

**Step 3 — Model Design:** A Sequential CNN was constructed (details in Section 10).

**Step 4 — Model Compilation:** The model was compiled with the Adam optimizer (learning rate = 0.0001), Binary Cross-Entropy loss (suited to two-class classification), and accuracy as the evaluation metric.

**Step 5 — Model Training:** The model was trained for **10 epochs**, using the training dataset for learning and the test dataset for validation at the end of every epoch.

**Step 6 — Model Evaluation:** After training, the model was evaluated on the test dataset to obtain the final test loss and test accuracy.

**Step 7 — Inference:** A helper function `predict_cancer_or_not()` was implemented to load a new image, preprocess it identically to the training pipeline, run it through the trained model, and print the predicted class label along with a confidence percentage.

## 9. AI / ML Techniques Used

This project is grounded in **Supervised Deep Learning**, specifically:

- **Convolutional Neural Networks (CNNs):** used as the core technique for automatic hierarchical feature extraction from image data (edges → textures → shapes → lesion patterns).
- **Binary Classification:** the task is framed as a two-class supervised learning problem (Cancer vs Non-Cancer), using a sigmoid output neuron and Binary Cross-Entropy loss.
- **Batch Normalization:** used after convolutional and dense layers to stabilize and accelerate training by normalizing intermediate activations.
- **Dropout Regularization:** a dropout rate of 0.3 is applied after the first dense layer to reduce overfitting by randomly deactivating neurons during training.
- **Gradient-based Optimization:** the Adam optimizer, an adaptive learning-rate gradient descent variant, is used to update network weights.
- **Transfer of raw pixels to probability (end-to-end learning):** no manual/hand-crafted feature extraction is used — the CNN itself learns relevant visual features directly from the image pixels, which is a hallmark of modern deep learning-based AI systems.

No symbolic AI techniques (such as fuzzy logic, expert systems, or heuristic search algorithms like A*) are used in this project; the AI component is entirely based on neural network-driven deep learning.

## 10. System / Model Architecture

### 10.1 Overall Pipeline

```
 ┌───────────────────┐     ┌────────────────────┐     ┌──────────────────┐     ┌───────────────────┐
 │   Raw Skin Lesion  │     │   Preprocessing     │     │  CNN Model        │     │   Prediction        │
 │   Image Dataset    │ --> │  (Resize 224x224,   │ --> │  (Feature          │ --> │   Cancer /          │
 │  (Kaggle, Train/   │     │  Batch=32, Label     │     │   Extraction +     │     │   Non-Cancer +      │
 │   Test folders)    │     │  Encoding)           │     │   Classification)  │     │   Confidence %      │
 └───────────────────┘     └────────────────────┘     └──────────────────┘     └───────────────────┘
```

### 10.2 CNN Layer Architecture

The model is implemented using the Keras `Sequential` API:

```
Input (224 x 224 x 3)
      │
      ▼
Conv2D (filters=6, kernel=3x3, stride=1, padding='valid', activation='relu')
      │
      ▼
BatchNormalization
      │
      ▼
MaxPooling2D (pool=2x2, stride=2)
      │
      ▼
Conv2D (filters=16, kernel=3x3, stride=1, padding='valid', activation='relu')
      │
      ▼
BatchNormalization
      │
      ▼
MaxPooling2D (pool=2x2, stride=2)
      │
      ▼
Flatten
      │
      ▼
Dense (128 units, activation='relu')
      │
      ▼
Dropout (rate=0.3)
      │
      ▼
BatchNormalization
      │
      ▼
Dense (1 unit, activation='sigmoid')  ──►  Output probability (Cancer likelihood)
```

This architecture follows a classic small-scale CNN design pattern (two convolution–pooling blocks followed by a fully connected classification head), broadly similar in spirit to early CNN architectures such as LeNet, adapted here for 224×224 RGB medical images and binary output.

### 10.3 Model Summary (as generated by Keras)

| Layer (type) | Output Shape | Parameters |
|---|---|---|
| Conv2D (6 filters, 3×3) | (None, 222, 222, 6) | 168 |
| BatchNormalization | (None, 222, 222, 6) | 24 |
| MaxPooling2D | (None, 111, 111, 6) | 0 |
| Conv2D (16 filters, 3×3) | (None, 109, 109, 16) | 880 |
| BatchNormalization | (None, 109, 109, 16) | 64 |
| MaxPooling2D | (None, 54, 54, 16) | 0 |
| Flatten | (None, 46656) | 0 |
| Dense (128, relu) | (None, 128) | 5,972,096 |
| Dropout (0.3) | (None, 128) | 0 |
| BatchNormalization | (None, 128) | 512 |
| Dense (1, sigmoid) | (None, 1) | 129 |

**Total parameters:** 5,973,873 (≈ 22.79 MB)
**Trainable parameters:** 5,973,573
**Non-trainable parameters:** 300

## 11. Implementation

**Technologies and Libraries Used:**

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow / Keras |
| Data Handling | `tensorflow.keras.preprocessing.image_dataset_from_directory`, NumPy |
| Visualization | Matplotlib |
| Dataset Acquisition | `kagglehub` |
| Development Environment | Jupyter Notebook (`Skin_Cancer.ipynb`) |

**Key implementation components:**

1. **Data pipeline** — `image_dataset_from_directory` builds an efficient `tf.data.Dataset` pipeline for both the Training and Testing folders, handling resizing and batching automatically.
2. **Model definition** — the CNN is defined using `keras.Sequential`, layered with `Conv2D`, `BatchNormalization`, `MaxPool2D`, `Flatten`, `Dense`, and `Dropout` layers.
3. **Compilation** — `model.compile()` is configured with the Adam optimizer (`learning_rate=0.0001`), `BinaryCrossentropy` loss, and `accuracy` metric.
4. **Training loop** — `model.fit()` is called with the training dataset, using the test dataset as `validation_data`, run for 10 epochs.
5. **Evaluation** — `model.evaluate()` computes the final loss and accuracy on the test set.
6. **Inference utility** — the custom function `predict_cancer_or_not(model, image_path)` loads a single image via `keras.preprocessing.image`, resizes it to 224×224, normalizes pixel values, expands dimensions to form a batch of size 1, and returns the predicted class label with a confidence percentage.

## 12. Results and Evaluation

### 12.1 Training History (10 Epochs)

| Epoch | Train Accuracy | Train Loss | Validation Accuracy | Validation Loss |
|---|---|---|---|---|
| 1 | 0.5141 | 0.9405 | 0.8088 | 0.8372 |
| 2 | 0.8486 | 0.3974 | 0.8235 | 1.7372 |
| 3 | 0.9133 | 0.2248 | 0.8186 | 2.0596 |
| 4 | 0.8782 | 0.2681 | 0.8284 | 1.6687 |
| 5 | 0.9645 | 0.1689 | 0.8186 | 1.0962 |
| 6 | 0.9764 | 0.1339 | 0.8088 | 0.7518 |
| 7 | 0.9626 | 0.1411 | 0.8186 | 0.7761 |
| 8 | 0.9725 | 0.1036 | 0.7990 | 0.8621 |
| 9 | 0.9901 | 0.0898 | 0.7794 | 0.9414 |
| 10 | 1.0000 | 0.0712 | 0.7451 | 1.0217 |

### 12.2 Final Test Evaluation

Running `model.evaluate()` on the test dataset produced:

**Test Accuracy: 74.51%**

### 12.3 Sample Inference

The `predict_cancer_or_not()` function was tested on a sample image from the Testing/Cancer folder:

> `predicted: Cancer (confidence: 93.79%)`

### 12.4 Observations

- The model reaches **100% training accuracy** by the final epoch, while **validation accuracy declines from a peak of ~82.8% (epoch 4) to 74.51%** by the end of training.
- Validation loss increases substantially over the epochs (from 0.84 to over 2.0 at points), while training loss steadily decreases.
- This divergence between training and validation performance is a clear indication of **overfitting**, which is expected given the very small training set (only 84 images) relative to the model's ~5.97 million parameters.
- Despite overfitting, the model still generalizes reasonably on the test set (74.51% accuracy) and produced a correct, high-confidence prediction on the sample inference image tested.

## 13. Advantages

- **Automated feature learning:** The CNN learns relevant visual patterns directly from raw pixels without manual feature engineering.
- **End-to-end pipeline:** The project demonstrates a complete AI workflow — data acquisition, preprocessing, model design, training, evaluation, and inference — in a single, reproducible notebook.
- **Fast inference:** Once trained, the model can classify a new lesion image in a fraction of a second, which could support rapid preliminary screening.
- **Reasonable baseline accuracy:** Achieves ~74.5% test accuracy and correctly classifies the tested sample image with high confidence (93.79%), demonstrating that the CNN has learned meaningful discriminative features despite the small dataset.
- **Extensible architecture:** The Sequential CNN design can be easily modified (more layers, transfer learning, data augmentation) to improve performance.

## 14. Limitations

- **Very small training dataset:** Only 84 training images were used, which is insufficient for robust deep learning and is a primary cause of the observed overfitting.
- **Overfitting:** The model achieves 100% training accuracy but a noticeably lower validation/test accuracy (74.51%), indicating poor generalization to unseen data.
- **No data augmentation:** The notebook does not apply techniques such as rotation, flipping, zoom, or brightness variation, which could have helped the model generalize better from limited data.
- **No advanced regularization/transfer learning:** The model is trained entirely from scratch with a relatively simple architecture; pretrained backbones (e.g., ResNet, EfficientNet, MobileNet) were not used, which typically perform better on small medical image datasets.
- **Binary classification only:** The system only distinguishes "Cancer" vs "Non_Cancer" and does not classify specific skin cancer subtypes (e.g., melanoma, basal cell carcinoma).
- **No clinical validation:** The model is a proof-of-concept and has not been validated against clinical/dermatological ground truth beyond the dataset labels; it is not fit for actual medical diagnostic use.

## 15. Future Scope

- Increasing the size and diversity of the training dataset to reduce overfitting and improve generalization.
- Applying **data augmentation** (rotation, flipping, zoom, contrast variation) to artificially expand the effective training set.
- Using **transfer learning** with pretrained CNN backbones (e.g., MobileNetV2, ResNet50, EfficientNet) fine-tuned on the skin lesion dataset.
- Extending the model to **multi-class classification** to distinguish between different types of skin lesions/cancers.
- Adding **explainability techniques** (e.g., Grad-CAM) to visualize which regions of an image influenced the model's prediction, improving trust and interpretability for clinical use.
- Deploying the trained model as a **web or mobile application** for accessible preliminary screening.
- Performing rigorous **cross-validation** and testing on external, independent datasets to assess real-world robustness.

## 16. Applications

- **Preliminary/assistive screening tool** for dermatologists to prioritize suspicious lesions for further examination.
- **Telemedicine platforms**, where patients in remote areas could upload lesion images for a preliminary AI-based assessment.
- **Educational tool** for demonstrating end-to-end CNN-based medical image classification in academic AI/ML courses.
- **Mobile health (mHealth) applications** for public self-screening awareness campaigns (with appropriate medical disclaimers).

## 17. Conclusion

This project successfully demonstrates the application of Convolutional Neural Networks — a core Artificial Intelligence / Deep Learning technique — to the problem of binary skin cancer image classification. Using a dataset of 84 training and 204 testing images sourced from Kaggle, a custom CNN was designed, trained for 10 epochs, and evaluated, achieving a training accuracy of 100% and a test accuracy of 74.51%. While the results reveal clear overfitting due to the limited dataset size, the project validates the overall feasibility of using deep learning for automated skin lesion classification and establishes a working, extensible pipeline. With a larger dataset, data augmentation, and transfer learning, the accuracy and reliability of such a system could be significantly improved, moving it closer to a genuinely useful decision-support tool in dermatological screening.

## 18. References

1. Kyle Graupe, *"Skin Cancer Binary Classification Dataset"*, Kaggle. Available at: kaggle.com/datasets/kylegraupe/skin-cancer-binary-classification-dataset.
2. TensorFlow Documentation, *tf.keras.utils.image_dataset_from_directory*, tensorflow.org.
3. Keras Documentation, *Keras API Reference (Sequential Model, Layers, Optimizers, Losses)*, keras.io.
4. Chollet, F., *Deep Learning with Python*, Manning Publications.
5. Goodfellow, I., Bengio, Y., Courville, A., *Deep Learning*, MIT Press.
6. Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization*. arXiv:1412.6980.
7. Project source code and results: `Skin_Cancer.ipynb`, Skin-cancer-Prediction repository.

---

*End of Synopsis*
