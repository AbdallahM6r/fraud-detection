

# Technical Report: Deep Learning-Based Intrusion Detection System

**Author:** Capstone Project Team

**Date:** October 22, 2025

---

## 1. Introduction

This technical report provides a detailed account of the design, implementation, and evaluation of a deep learning-based Intrusion Detection System (IDS). The project was undertaken as a capstone for the fulfillment of academic requirements, with the goal of creating a robust and effective system for detecting modern cyber threats. This document serves as a comprehensive guide to the project, covering the system architecture, data preprocessing pipeline, deep learning model implementations, and experimental results.

### 1.1. Project Objectives

The primary objectives of this project were as follows:

*   To conduct a thorough review of existing intrusion detection systems and the application of deep learning in cybersecurity.
*   To design a modular and scalable system architecture for a deep learning-based IDS.
*   To implement and train multiple deep learning models, including a Convolutional Neural Network (CNN), a Recurrent Neural Network (RNN) with Long Short-Term Memory (LSTM), and a hybrid CNN-LSTM model.
*   To evaluate the performance of the implemented models on two benchmark datasets, NSL-KDD and CICIDS2017.
*   To create a comprehensive set of documentation, including a research paper, a technical report, and a user guide.

### 1.2. Scope

The scope of this project includes the end-to-end development of a deep learning-based IDS, from data acquisition and preprocessing to model training, evaluation, and documentation. The project focuses on the classification of network traffic as either benign or malicious, and does not include the development of a real-time packet capture and analysis engine. The system is designed to be trained and evaluated offline using existing datasets.

---



## 2. System Design

This section details the architecture and design of the deep learning-based Intrusion Detection System. The system is designed to be modular, allowing for easy extension and maintenance.

### 2.1. System Architecture

The overall system architecture is composed of four main stages: Data Collection, Data Preprocessing, Threat Detection, and Alerting & Reporting. This modular design ensures a clear separation of concerns and facilitates independent development and testing of each component.

![System Architecture Diagram](system_architecture.png)

**Figure 1: High-Level System Architecture**

*   **Data Collection:** Captures raw network traffic (PCAP files).
*   **Data Preprocessing:** Transforms raw data into a structured format suitable for deep learning models.
*   **Threat Detection:** Employs deep learning models to classify network flows.
*   **Alerting & Reporting:** Generates alerts and reports for detected threats.

### 2.2. Data Preprocessing Pipeline

The data preprocessing pipeline is a critical component that prepares the data for the deep learning models. The pipeline consists of several stages designed to clean, normalize, and encode the data.

![Data Preprocessing Pipeline](data_preprocessing_pipeline.png)

**Figure 2: Data Preprocessing Pipeline**

*   **Flow Generation:** Raw PCAP files are converted into network flows using CICFlowMeter.
*   **Feature Extraction:** Over 80 statistical features are extracted from each flow.
*   **Data Cleaning:** Handling of missing values, duplicates, and infinite values.
*   **Data Normalization:** Scaling numerical features to a [0, 1] range using Min-Max scaling.
*   **Data Encoding:** Converting categorical features to a numerical format using one-hot encoding.

---



## 3. Implementation Details

This section provides a detailed overview of the implementation of the deep learning models and the software environment used for the project.

### 3.1. Software and Libraries

The project was implemented in Python 3.8, leveraging the following key libraries:

*   **TensorFlow and Keras:** For building and training the deep learning models.
*   **Scikit-learn:** For data preprocessing and evaluation metrics.
*   **Pandas and NumPy:** For data manipulation and numerical operations.
*   **Matplotlib and Seaborn:** For data visualization.

### 3.2. Deep Learning Model Architectures

Three distinct deep learning models were implemented to provide a comprehensive analysis of network traffic.

#### 3.2.1. CNN Model

The CNN model is designed to capture spatial features from the network flow data. The architecture consists of three 1D convolutional layers with ReLU activation, followed by max-pooling and dropout layers for regularization. The final classification is performed by a series of dense layers with a sigmoid output.

![CNN Model Architecture](cnn_model_architecture.png)

**Figure 3: CNN Model Architecture**

#### 3.2.2. RNN-LSTM Model

The RNN-LSTM model is designed to capture temporal dependencies in the network traffic. The architecture consists of three LSTM layers with recurrent dropout, followed by dense layers for classification.

![RNN-LSTM Model Architecture](rnn_lstm_model_architecture.png)

**Figure 4: RNN-LSTM Model Architecture**

#### 3.2.3. Hybrid CNN-LSTM Model

The hybrid model combines the strengths of both CNNs and LSTMs. The CNN layers first extract spatial features, which are then fed into the LSTM layers to model temporal patterns. This allows the model to learn both spatial and temporal features, leading to improved performance.

![Hybrid CNN-LSTM Model Architecture](hybrid_cnn_lstm_model_architecture.png)

**Figure 5: Hybrid CNN-LSTM Model Architecture**

---

