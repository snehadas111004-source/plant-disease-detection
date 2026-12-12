# Tomato Leaf Disease Detection using Image Processing

A Python project that identifies tomato leaf diseases from leaf images using
colour segmentation, feature extraction and classification. It uses classical
image processing and machine learning, with no deep learning. It also gives
simple advice for the farmer.

## Objective
To build an image processing pipeline that identifies plant diseases from leaf
images, so that farmers can take action in time.

## Dataset
PlantVillage dataset from Kaggle (abdallahalidev/plantvillage-dataset).
Three tomato classes were used:

- Tomato___healthy
- Tomato___Early_blight
- Tomato___Late_blight

400 images were randomly sampled from each class (1200 in total) and resized to
128 x 128 pixels. The file list is sorted and a random seed of 42 is used, so the
same images are picked on every run.

## Method

1. **Preprocessing**: resize to 128 x 128, Gaussian blur (5 x 5 kernel), convert RGB to HSV.
2. **Leaf segmentation**: Otsu threshold on the saturation channel separates the
   leaf from the plain background. Morphological closing and opening clean the mask.
3. **Disease segmentation**: inside the leaf, pixels outside the green hue range
   (H 35 to 85) are marked as diseased.
4. **Feature extraction (12 features)**:
   - diseased area as a percentage of the leaf
   - number of separate diseased spots (spots smaller than 10 pixels are ignored)
   - mean and standard deviation of H, S and V (6 values)
   - GLCM texture: contrast, homogeneity, energy, correlation
5. **Classification**: Random Forest (100 trees), trained on 80% of the images
   and tested on the remaining 20% (stratified split: 960 train, 240 test).
6. **Comparison**: Random Forest was compared with SVM and KNN on the same
   split, and with 5-fold cross-validation.
7. **Prediction and advice**: a new leaf image is processed in the same way. The
   program shows the predicted disease, the diseased area marked in red, the
   model's confidence, and a short advice message. If the confidence is below
   60%, it says it is not sure.

## Results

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

Random Forest, per class (test set, 240 images):

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Healthy | 0.85 | 0.96 | 0.90 |
| Early blight | 0.76 | 0.86 | 0.81 |
| Late blight | 0.88 | 0.64 | 0.74 |

Average diseased area (% of leaf): healthy 12.4%, early blight 30.7%,
late blight 34.5%.

## Limitations

- Dark shadows on a leaf can be counted as diseased area, because they are not green.
- Early blight and late blight are sometimes confused with each other. Late blight
  has the lowest recall, because some late blight leaves are predicted as early blight.
- Only 3 classes of one crop (tomato) are covered, and the dataset images were
  taken on plain backgrounds. Photos taken in a real field may give worse results.
- The advice messages are general guidance. Farmers should ask a local
  agriculture officer for the exact treatment.

## Files

- `image_processing_project.ipynb`: the complete notebook (code and outputs)
- `leaf_model.pkl`: the trained Random Forest model
- `README.md`: this file

## How to run

1. Download the PlantVillage dataset from Kaggle.
2. From the `color` folder, copy the three tomato class folders listed above into
   a new folder named `leaves`, and zip it as `leaves.zip`.
3. Open the notebook in Google Colab and upload `leaves.zip` to the Colab files panel.
4. Run all the cells in order (Runtime > Run all).

Libraries used: OpenCV (opencv-python), NumPy, pandas, Matplotlib,
scikit-learn, scikit-image, joblib. All of them are already available in Google Colab.

## Future work

- Better handling of shadows and lighting
- More crops and more diseases
- A deep learning model (CNN) to improve accuracy
