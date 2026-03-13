# Building-GAN: Synthetic Handwriting Generation

This project explores generative modeling techniques to create synthetic, human-like handwriting images. The primary objective is to evaluate how **Conditional Generative Adversarial Networks (cGAN)** and **Conditional Diffusion Models (DDPM)** can be used to generate robust synthetic data, specifically for improving CAPTCHA systems against automated bots.

## 🚀 Project Overview

We use the **MNIST dataset** (28x28 grayscale handwritten digits) as our foundation. Both models are conditioned on the digit labels (0–9), allowing us to generate specific characters on demand.

### Key Features
*   **Data Pipeline**: Full preprocessing and normalization pipeline for generative tasks.
*   **cGAN Architecture**: Implementation of a deep convolutional GAN with label embeddings for conditional generation.
*   **Diffusion Model**: A Conditional Denoising Diffusion Probabilistic Model (DDPM) powered by a U-Net denoiser with timestep and label embeddings.
*   **Evaluation Module**: Comparative analysis using **Frechet Inception Distance (FID)** and a "Utility Test" (training a separate classifier on synthetic data to measure its realism).

---

## 📂 Project Structure

```text
├── 00_data_preparation.ipynb    # Loading, normalizing, and visualizing MNIST
├── 01_cGAN_training.ipynb       # Building and training the cGAN
├── 02_diffusion_training.ipynb  # Building and training the Diffusion Model
├── 03_evaluation.ipynb          # Comparative analysis (FID & Utility)
├── data_utils/                  # Data loading scripts
├── model/                       # Model definitions (cGAN, U-Net)
├── training/                    # Training loop implementations
├── utils/                       # Visualisation and checkpoint helpers
└── requirements.txt             # Project dependencies
```

---

## 🛠️ Models Implemented

### 1. Conditional GAN (cGAN)
*   **Generator**: Transforms random noise and class labels into 28x28 images.
*   **Discriminator**: Learns to distinguish between real images and synthetic images, also conditioned on labels.
*   **Training**: Optimized through adversarial loss (BCE) for 40-50 epochs.

### 2. Conditional Diffusion (DDPM)
*   **Forward Process**: Adds Gaussian noise over a series of timesteps.
*   **Reverse Process (The Model)**: A Conditional U-Net that learns to predict and remove noise at each timestep.
*   **Benefit**: Generally offers better stability and diversity compared to GANs, at the cost of higher sampling time.

---

## 📊 Evaluation & Results

We compare the generated images using two main criteria:
1.  **FID Score**: Measuring the statistical distance between the real distribution and the synthetic ones.
2.  **Downstream Utility**: We train a CNN classifier on synthetic data. A higher accuracy on the real test set indicates the synthetic data captures the "essence" of real handwriting effectively.

---

## ⚙️ Setup & Installation

1.  **Clone the repository**:
    ```bash
    git clone git@github.com:albertoivo/building-gan.git
    cd building-gan
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the notebooks**:
    Start with `00_data_preparation.ipynb` to setup the data, then proceed to training.

---

## 📝 Dependencies

*   PyTorch
*   Torchvision
*   Torchmetrics (for FID)
*   Matplotlib
*   Numpy
*   Tqdm
