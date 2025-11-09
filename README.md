# DeluluDetectives-ML-DeepFake

**A Deep Learning Approach for Real vs. Fake Image Classification**

> Hybrid MTCNN + EfficientNetB0 pipeline for robust deepfake detection — built for speed, explainability and easy deployment.

---

## 🚀 Project Overview

DeluluDetectives (ML Synergy Model) is a deepfake-detection project that classifies images as **Real** or **Fake (AI-generated)**. The pipeline combines MTCNN for precise face detection and cropping with EfficientNetB0 as a feature extractor and a small dense classifier head. The result is a compact, high-performance model suitable for research, competitions, and lightweight deployment.

This repository contains code, training notebooks, and utilities designed to preprocess large image collections, train the classifier, evaluate results, and run inference on unseen images.

---

## ⭐ Key Features

* **Face-first preprocessing**: MTCNN crops faces to standardize inputs.
* **Efficient feature extraction**: EfficientNetB0 backbone (ImageNet pretrained) with global average pooling.
* **Balanced training**: Dataset balancing during preprocessing to reduce bias.
* **Lightweight classifier head**: Dense layers for fast training and inference.
* **Evaluation suite**: Accuracy, Precision, Recall, F1, ROC-AUC + confusion matrix and training curves.
* **Explainability ready**: Easy integration with Grad-CAM / SHAP.

---

## 📁 Dataset Structure

```
DATASET/
│
├── real_cifake_images/          # Real image samples
├── fake_cifake_images/          # AI-generated (fake) images
│
├── real_cifake_preds.json       # Metadata & labels for real images
└── fake_cifake_preds.json       # Metadata & labels for fake images
```

Both `.json` files map image filenames to metadata (or labels). The preprocessing code merges these and auto-handles file extensions like `.jpg`, `.jpeg` and `.png`.

---

## ⚙️ Preprocessing Pipeline (what happens under the hood)

1. **Load & merge JSON metadata** into a single `{image_path: label}` mapping.
2. **File path resolution**: tolerant matching across common extensions.
3. **Face detection (MTCNN)**: detect faces, crop the most prominent face per image.
4. **Resize & normalize** to `224×224×3` (EfficientNetB0 expected size).
5. **Optional augmentation**: random flips, rotations, zooms to improve generalization.
6. **Balanced sampling** to avoid class imbalance during training.
7. **Save** preprocessed examples (optional) for fast experiment iteration.

---

## 🧩 Model Architecture

* **Base**: `EfficientNetB0` (pretrained on ImageNet) — base layers typically frozen during initial training.
* **Pooling**: Global Average Pooling on top of the convolutional features.
* **Dense head**:

  * Dense(512) → ReLU → Dropout
  * Dense(128) → ReLU → Dropout
  * Dense(1) → Sigmoid
* **Loss**: Binary Crossentropy
* **Optimizer**: Adam
* **Metrics**: Accuracy, Precision, Recall (and derived F1), ROC-AUC

---

## 🏋️ Training Details (recommended)

* **Epochs**: 20 (adjust as needed)
* **Batch size**: 32
* **Train/Val split**: 80/20
* **Callbacks**: `EarlyStopping` (monitor val_loss/patience=3), `ModelCheckpoint` (save best weights)
* **Data augmentation**: flips, small rotations, zooms

Example training snippet (high-level):

```bash
# from project root
jupyter notebook ML_Synergy_Model.ipynb
# or run the training script
python train.py --data_dir DATASET --epochs 20 --batch_size 32
```

---

## 📊 Evaluation & Results

Tracked metrics (examples from experiments):

| Metric    | Example Score |
| --------- | ------------- |
| Accuracy  | ~97%          |
| Precision | ~96%          |
| Recall    | ~98%          |
| F1-Score  | ~97%          |

> Note: these numbers are dataset-dependent. Always run cross-validation and test on a held-out set for robust estimates.

Visual artifacts provided:

* Training curves (accuracy / loss)
* Confusion matrix
* ROC curve

---

## 🔎 Inference Pipeline

1. Read images from `TEST/` (e.g. `glob.glob('/content/TEST/*.jpg')`).
2. Run same preprocessing: face detection, crop, resize, normalize.
3. Load trained model weights and run forward pass.
4. Convert sigmoid output → class (`0` = Real, `1` = Fake).
5. Export predictions to CSV/JSON for submission.

Example inference script usage:

```bash
python inference.py --model checkpoints/best_model.h5 --input_dir TEST --output predictions.csv
```

---

## 🔧 Installation / Requirements

Recommended Python environment (tested):

```text
Python 3.10+
```

Install dependencies:

```bash
pip install -U tensorflow==2.19.0 tensorflow-text==2.19.0 tensorflow-decision-forests==1.12.0 mtcnn efficientnet pillow tqdm numpy pandas matplotlib scikit-learn
```

> If you use GPU acceleration, ensure your TensorFlow version is compatible with your CUDA/cuDNN drivers.

---

## 📂 Project Structure

```
ML_Synergy_Model/
├── ML_Synergy_Model.ipynb      # Notebook walkthrough
├── train.py                    # Training script
├── inference.py                # Inference utilities
├── utils/
│   ├── preprocessing.py        # MTCNN + cropping + augmentation
│   ├── dataset.py              # tf.data pipeline wrappers
│   └── metrics.py              # custom metrics & evaluation helpers
├── checkpoints/                # model checkpoints
├── logs/                       # tensorboard / training logs
├── DATASET/                    # (not included) images and JSONs
├── TEST/                       # test images
└── README.md                   # this file
```

---

## 🔬 Tips, Caveats & Best Practices

* **Face detection failures**: keep a fallback—if MTCNN fails, optionally use the full image (resized) or retry with relaxed MTCNN thresholds.
* **Class imbalance**: if your dataset is heavily imbalanced, use oversampling, class weights or focal loss.
* **Overfitting**: watch for large gaps between train/val; use stronger augmentation or unfreeze parts of EfficientNet progressively.
* **Generalization**: test on images from different sources (social media, cameras, generators) to detect dataset bias.

---

## 🔮 Future Work

* Integrate Vision Transformer (ViT) backbone for improved global context understanding.
* Add Grad-CAM / SHAP visualizations for explainability.
* Deploy as a lightweight TensorFlow Lite model for edge devices (mobile apps).
* Build a Streamlit / Gradio dashboard for live demo and rapid labeling.

---

## 🤝 Contributing

Contributions are welcome! Suggested workflow:

1. Fork the repo
2. Create a feature branch `feature/my-change`
3. Add tests / notebooks demonstrating change
4. Open a PR with a clear description

Please follow the coding style in the repository and document any new scripts or data transformations.

---

## 📜 License

This project is released under the **MIT License**. See `LICENSE` for details.

---

*Ready to detect the delulu — one face at a time.*
