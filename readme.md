# FashionMNIST PyTorch Classifier 

An end-to-end Deep Learning pipeline built with PyTorch to classify clothing items using the **FashionMNIST** dataset. This project serves as a robust boilerplate for image classification tasks, featuring a custom Convolutional Neural Network (CNN), an automated training and evaluation loop, and a comprehensive visualization dashboard.

## Overview

This project demonstrates the core concepts of Computer Vision and Deep Learning. Instead of relying on pre-built high-level training functions, it implements the entire training lifecycle from scratch. It efficiently handles data loading, forward/backward passes, metric calculation on the GPU, and data visualization.

## Key Features

* **Custom CNN Architecture:** A modular `nn.Module` containing multi-layered convolutional blocks (Conv2d, ReLU, MaxPool2d) and a fully connected linear classifier.
* **Hardware Acceleration:** Automatically detects and utilizes NVIDIA GPUs (CUDA) for significantly faster training, falling back to CPU if a GPU is unavailable.
* **Advanced Metric Tracking:** Integrates `torchmetrics` to calculate **Accuracy, Precision, and F1-Score** per batch and average them per epoch.
* **Interactive Progress:** Uses `tqdm` to display clean, real-time progress bars during the training and validation loops.
* **Automated Data Visualization:** Generates a 4-panel Matplotlib dashboard at the end of training to visualize learning curves and metric trends over time.

## Dataset: FashionMNIST

The project automatically downloads and extracts the FashionMNIST dataset. 
* **Content:** 60,000 training images and 10,000 testing images.
* **Format:** 28x28 pixel grayscale images.
* **Classes (10):** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

## Prerequisites & Installation

Make sure you have Python 3.8+ installed. You can install the required dependencies using `pip`:

```bash
pip install -r requirements.txt