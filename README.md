\# AI Image Detector



A convolutional neural network that classifies images as real or AI-generated, built with TensorFlow/Keras on the CIFAKE dataset.



\## Overview



This project trains a CNN to distinguish real photographs from AI-generated synthetic images. The dataset (CIFAKE) pairs real images from CIFAR-10 with AI-generated counterparts produced using Stable Diffusion, giving a balanced, well-labeled set for binary classification.



\## Dataset



\- \*\*Source:\*\* \[CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) (Kaggle)

\- \*\*Size:\*\* 120,000 images total (32x32 pixels)

\- \*\*Split:\*\* 100,000 train / 20,000 test, with 20,000 further held out from training for validation (80,000 images actually used for training)

\- \*\*Classes:\*\* Balanced 50/50 real vs. AI-generated in both train and test sets



\## Model Architecture



A CNN with three convolutional blocks of increasing depth:



\- Conv2D (32 filters) → MaxPooling

\- Conv2D (64 filters) → MaxPooling

\- Conv2D (128 filters) → MaxPooling

\- GlobalAveragePooling2D → Dropout (0.3) → Dense(1, sigmoid)



\*\*93,377 trainable parameters.\*\*



Trained with the Adam optimizer and binary cross-entropy loss, using early stopping (patience=3, restoring best weights) to prevent overfitting. Training ran on CPU.



\## Results



| Metric | Score |

|---|---|

| Test Accuracy | 90.91% |

| AUC | 0.9747 |

| Precision (FAKE) | 87.56% |

| Recall (FAKE) | 95.37% |



The model is notably better at catching AI-generated images (95% recall) than avoiding false positives on real images — it errs on the side of flagging content as AI-generated rather than letting synthetic images slip through undetected.



!\[Training History](training\_history.png)



\## Key Takeaway



An AI detector outputs a \*probability\*, not a certainty. Even a well-performing model like this one (90%+ accuracy) will misclassify roughly 1 in 10 images — a reminder that these tools are useful signals, not infallible verdicts.



\## Tech Stack



\- Python, TensorFlow / Keras

\- NumPy, Pandas

\- Matplotlib, Seaborn

\- scikit-learn



\## Acknowledgments



Built while following and adapting a tutorial by \[@lerabyte](https://github.com/lerabyte).

