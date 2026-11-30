# Pneumonia Detection from Chest X-rays (PneumoniaMNIST)

A learning project comparing a baseline CNN with a transfer-learning model (ResNet18) for binary classification of chest X-ray images (normal vs pneumonia). Built with Python, PyTorch, OpenCV-compatible preprocessing and Matplotlib in Google Colab.

**This is an educational project, not a diagnostic tool. It has no clinical validation.**

## Dataset
PneumoniaMNIST from [MedMNIST](https://medmnist.com/) (28×28 grayscale chest X-rays). Split: 4,708 train / 524 validation / 624 test. The training set is imbalanced: 3,494 pneumonia (74%) and 1,214 normal (26%). Please cite MedMNIST and the original chest X-ray data as described on the MedMNIST website.

## Methods
- **Baseline CNN:** two convolution and pooling blocks, followed by a small fully connected classifier with dropout.
- **ResNet18:** ImageNet-pretrained, with the final layer replaced by a single output. Images were resized to 64×64 and the grayscale channel repeated three times.
- **Training:** Adam optimiser, binary cross-entropy loss weighted for class imbalance, and the checkpoint with the lowest validation loss kept.
- **Evaluation:** accuracy, sensitivity, specificity and AUC on the held-out test set, with a fixed decision threshold of 0.5.

## Results (test set, 624 images)

| Metric | Baseline CNN | ResNet18 |
|---|---|---|
| Accuracy | 0.901 | 0.897 |
| Sensitivity | 0.972 | 0.992 |
| Specificity | 0.782 | 0.739 |
| AUC | 0.950 | 0.965 |
| Missed pneumonia (FN) | 11 | 3 |
| False alarms (FP) | 51 | 61 |

![Baseline learning curves](images/baseline_learning_curves.png)
![Baseline confusion matrix](images/baseline_confusion_matrix.png)
![ResNet18 confusion matrix](images/resnet18_confusion_matrix.png)

## Observations
- Accuracy is essentially tied between the two models. The difference is about 2 to 3 images.
- ResNet18 missed fewer pneumonia cases but raised more false alarms. Its higher AUC suggests better ranking, but this comes from a single run on a small test set.
- ResNet18 overfit quickly. Its best validation loss was reached early, and further epochs did not help.
- Both models are clearly more sensitive than specific. A model that always predicted pneumonia would score 62.5% accuracy on this test set, so accuracy alone is not enough.

## Limitations
- Low-resolution images (28×28, upscaled to 64×64 for ResNet18)
- One dataset, a single training run, no repeated seeds and no confidence intervals
- Small test set; threshold fixed at 0.5 and not tuned
- Class imbalance in training data
- No external or clinical validation

## Possible next steps
Tune the decision threshold on the validation set, repeat runs with different seeds, try higher-resolution data, and add explainability (for example Grad-CAM).

## Tools
Python, PyTorch, torchvision, MedMNIST, scikit-learn, NumPy, Matplotlib, Google Colab.