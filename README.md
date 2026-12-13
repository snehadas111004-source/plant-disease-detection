# Tomato Leaf Disease Detection using Image Processing

A Python project that identifies tomato leaf diseases from leaf images using
colour segmentation, feature extraction and a machine learning classifier. It
uses classical image processing and machine learning, with no deep learning. It
also gives simple advice for the farmer and was tested on photos of real tomato
plants.

## Table of Contents

1. [Objective](#objective)
2. [Technologies Used](#technologies-used)
3. [Datasets](#datasets)
4. [Project Pipeline](#project-pipeline)
5. [Features Used](#features-used)
6. [Results](#results)
7. [Field Test on Real Photos](#field-test-on-real-photos)
8. [Limitations](#limitations)
9. [Project Structure](#project-structure)
10. [How to Run](#how-to-run)
11. [Future Work](#future-work)

## Objective

To build an image processing pipeline that identifies plant diseases from leaf
images, so that farmers can take action in time. Every step uses simple, visible
image processing, and the decisions can be traced back to 12 measurable features.

## Technologies Used

| Category | Tool | Used for |
|---|---|---|
| Language | Python 3 | Whole project |
| Environment | Google Colab | Running the notebook |
| Image processing | OpenCV (opencv-python) | Resize, blur, HSV conversion, thresholding, morphology, spot counting |
| Texture features | scikit-image | GLCM texture (contrast, homogeneity, energy, correlation) |
| Numerical work | NumPy | Arrays and calculations |
| Data tables | pandas | Feature table and results table |
| Machine learning | scikit-learn | Random Forest, SVM, KNN, train/test split, cross-validation, metrics |
| Model saving | joblib | Saving and loading `leaf_model.pkl` |
| Plots | Matplotlib | Leaf images, masks, confusion matrix, feature importance |
| Version control | Git and GitHub | Hosting the project |

All libraries are already available in Google Colab.

## Datasets

### 1. PlantVillage (training and testing)

PlantVillage dataset from Kaggle (`abdallahalidev/plantvillage-dataset`). Three
tomato classes were used:

| Class | Images available | Images used |
|---|---|---|
| Tomato___healthy | 1591 | 400 |
| Tomato___Early_blight | 1000 | 400 |
| Tomato___Late_blight | 1909 | 400 |

400 images were randomly sampled from each class (1200 in total) and resized to
128 x 128 pixels. The file list is sorted and a random seed of 42 is used, so the
same images are picked on every run.

### 2. Field test photos (own photos)

Photos of real tomato leaves, each cropped to a single leaf and used only for
testing, never for training. They are provided in `field_test.zip`. See
[Field Test on Real Photos](#field-test-on-real-photos).

## Project Pipeline

```
Leaf image
   |
   v
Preprocessing: resize 128x128 -> Gaussian blur (5x5) -> RGB to HSV
   |
   v
Leaf segmentation: Otsu threshold on saturation -> clean mask (close, open)
   |
   v
Disease segmentation: leaf pixels that are not green
   |
   v
Feature extraction: 12 features (area, spots, colour, texture)
   |
   v
Classifier: Random Forest (100 trees)
   |
   v
Output: predicted class + confidence + red disease overlay + farmer advice
```

Step by step:

1. **Preprocessing**: resize to 128 x 128, Gaussian blur (5 x 5 kernel), convert RGB to HSV.
2. **Leaf segmentation**: Otsu threshold on the saturation channel separates the
   leaf from the plain background. Morphological closing and opening (5 x 5) clean the mask.
3. **Disease segmentation**: inside the leaf, pixels that are not green are marked
   as diseased. Green is defined as hue 35 to 85 with saturation and brightness of
   at least 40, so very dark pixels also count as diseased. A small opening (3 x 3)
   removes specks.
4. **Feature extraction**: 12 numbers are measured for every leaf (see below).
5. **Classification**: Random Forest (100 trees), trained on 80% of the images
   and tested on the remaining 20% (stratified split: 960 train, 240 test).
6. **Comparison**: Random Forest was compared with SVM (RBF kernel) and KNN
   (k = 5) on the same split, and with 5-fold cross-validation. SVM and KNN use
   feature scaling.
7. **Prediction and advice**: a new leaf image is processed in the same way. The
   program shows the predicted disease, the diseased area marked in red, the
   model's confidence, and a short advice message. If the confidence is below
   60%, it says it is not sure.

## Features Used

| # | Feature | Meaning |
|---|---|---|
| 1 | disease_percent | Diseased area as a percentage of the leaf |
| 2 | spot_count | Number of separate diseased spots (spots smaller than 10 pixels ignored) |
| 3-4 | H_mean, H_std | Mean and spread of hue inside the leaf |
| 5-6 | S_mean, S_std | Mean and spread of saturation inside the leaf |
| 7-8 | V_mean, V_std | Mean and spread of brightness inside the leaf |
| 9 | contrast | GLCM texture: difference between neighbouring pixels |
| 10 | homogeneity | GLCM texture: how similar neighbouring pixels are |
| 11 | energy | GLCM texture: uniformity of the texture |
| 12 | correlation | GLCM texture: how pixel values relate to their neighbours |

## Results

Test results on the PlantVillage images (240 test images):

| Model | Test accuracy | 5-fold CV accuracy |
|---|---|---|
| Random Forest | 82.08% | 85.08% |
| SVM | 84.58% | 86.33% |
| KNN | 80.00% | 84.67% |

SVM scored slightly higher than Random Forest in this run, and KNN was lowest.
The difference between Random Forest and SVM is small. Random Forest was kept
as the main model because its decisions are easy to explain (feature
importance), and it is the model saved in `leaf_model.pkl` and used for
predictions.

Random Forest, per class (test set):

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Healthy | 0.85 | 0.96 | 0.90 |
| Early blight | 0.76 | 0.86 | 0.81 |
| Late blight | 0.88 | 0.64 | 0.74 |

Average diseased area (% of leaf): healthy 12.4%, early blight 30.7%,
late blight 34.5%.

## Field Test on Real Photos

To check how the model behaves outside the lab, the saved model (`leaf_model.pkl`)
was tested on 8 photos of real tomato leaves. Each photo was cropped to one leaf
and processed in exactly the same way as the training images. No retraining was done.

| Photo | My note about the leaf | Model says | Confidence | Diseased area |
|---|---|---|---|---|
| leaf_10 | looked healthy | Late blight | 59% | 8.4% |
| leaf_01 | unsure (faint light patches) | Late blight | 54% | 4.4% |
| leaf_02 | looked unhealthy (mottled), cause not known | Late blight | 50% | 2.7% |
| leaf_08 | looked unhealthy (mottled), cause not known | Late blight | 53% | 9.9% |
| leaf_09 | looked unhealthy (yellowing), cause not known | Late blight | 49% | 32.4% |
| leaf_03 | low quality (blurry) | Late blight | 43% | 2.1% |
| leaf_04 | low quality (small, blurry) | Late blight | 50% | 1.3% |
| leaf_06 | low quality (low resolution) | Late blight | 58% | 0.2% |

The notes in the table are my own judgement from looking at the leaves. They were
not confirmed by an expert or a lab test.

**What the test showed**

- The model predicted **Late blight for all 8 photos**, including the leaf that
  looked healthy.
- Every confidence was below 60%, so the program's "not sure" message applies to
  all of them.
- For most photos the diseased area was small, yet the prediction was still late
  blight. One possible reason, which was not tested, is that the colour and
  texture values of real leaves are different from the PlantVillage images the
  model learned from.

**Conclusion:** the model works on PlantVillage images (about 82-85%), but on
these real photos it did not give useful predictions. Training on real photos
would be needed before it can be used outside the lab. This is a small test (8
photos, only one leaf that looked healthy, notes not expert-confirmed), so it
shows a direction and is not a final measurement.

## Limitations

- On the real photos the model predicted late blight every time with low
  confidence (see the field test above).
- Dark shadows on a leaf can be counted as diseased area, because they are not green.
- Early blight and late blight are sometimes confused with each other. Late blight
  has the lowest recall, because some late blight leaves are predicted as early blight.
- Only 3 classes of one crop (tomato) are covered, and the training images were
  taken on plain backgrounds.
- The field test is small (8 photos), and the notes on the photos are my own
  judgement.
- Wide photos are squeezed into a 128 x 128 square, which slightly changes how the
  leaf looks.
- The advice messages are general guidance. Farmers should ask a local
  agriculture officer for the exact treatment.

## Project Structure

```
plant-disease-detection/
├── README.md                          This file
├── image_processing_project.ipynb     Complete notebook (code and outputs)
├── leaf_model.pkl                     Trained Random Forest model
└── field_test.zip                     Real tomato leaf photos used in the field test
```

Sections inside the notebook, in order:

1. Load the data
2. Load and resize images
3. Segment leaf and diseased spots
4. Extract features
5. Train and test the Random Forest
6. Farmer advice and a low-confidence warning
7. Compare classifiers and save the model

These are followed by cells that unzip `field_test.zip` and run the saved model
on the field photos.

## How to Run

1. Download the PlantVillage dataset from Kaggle.
2. From the `color` folder, copy the three tomato class folders listed above into
   a new folder named `leaves`, and zip it as `leaves.zip`.
3. Open the notebook in Google Colab and upload `leaves.zip` to the Colab files panel.
4. To run the field test at the end, also upload `field_test.zip` to the Colab
   files panel. If you skip it, run the cells only up to the model-saving step.
5. Run all the cells in order (Runtime > Run all).

## Future Work

- Train on real photos so the model works outside the lab
- Better handling of shadows and lighting
- Test on more real photos, with labels confirmed by an expert
- More crops and more diseases
- A deep learning model (CNN) to improve accuracy
