# Deep Learning-Based Intrusion Detection System

## Capstone Project

A comprehensive implementation of deep learning models for network intrusion detection, featuring CNN, RNN-LSTM, and Hybrid CNN-LSTM architectures.

## Project Overview

This project implements a state-of-the-art intrusion detection system capable of identifying suspicious network activities and cyber threats in real-time. By analyzing network traffic patterns, the system classifies normal versus malicious activities to enhance cybersecurity resilience.

## Features

- **Multiple Deep Learning Architectures:**
  - Convolutional Neural Network (CNN) for spatial feature extraction
  - Recurrent Neural Network with LSTM for temporal pattern recognition
  - Hybrid CNN-LSTM combining both approaches

- **Comprehensive Data Preprocessing:**
  - Automated data cleaning and normalization
  - Feature extraction and encoding
  - Train/validation/test split with stratification

- **Advanced Evaluation Metrics:**
  - Accuracy, Precision, Recall, F1-Score
  - ROC Curve and AUC
  - Confusion Matrix
  - False Positive/Negative Rates

- **Visualization Tools:**
  - Training history plots
  - Confusion matrices
  - ROC curves
  - Model comparison charts

## Project Structure

```
ids_project/
├── data/                      # Dataset directory
├── models/                    # Model implementations
│   ├── cnn_model.py          # CNN model
│   ├── rnn_lstm_model.py     # RNN-LSTM model
│   ├── hybrid_cnn_lstm_model.py  # Hybrid model
│   └── saved/                # Saved trained models
├── utils/                     # Utility modules
│   ├── data_preprocessing.py # Data preprocessing utilities
│   └── evaluation.py         # Evaluation and visualization
├── notebooks/                 # Jupyter notebooks for experiments
├── results/                   # Training results and plots
├── main_train.py             # Main training script
└── README.md                 # This file
```

## Requirements

### Hardware Requirements

- **GPU:** NVIDIA GPU with CUDA support (e.g., RTX series, A100)
- **RAM:** At least 16GB
- **Storage:** At least 100GB for datasets and models

### Software Requirements

- Python 3.8 or higher
- TensorFlow 2.x
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Installation

1. Clone the repository or download the project files

2. Install required packages:
```bash
pip install tensorflow numpy pandas scikit-learn matplotlib seaborn
```

3. For GPU support, ensure CUDA and cuDNN are properly installed

## Usage

### 1. Prepare Dataset

Place your dataset CSV file in the `data/` directory. The dataset should have:
- Feature columns representing network traffic characteristics
- A label column (default name: 'Label') indicating Normal or Attack

Supported datasets:
- NSL-KDD
- CICIDS2017
- CICIDS2018
- Custom datasets with similar structure

### 2. Configure Training

Edit `main_train.py` to set:
- `DATASET_PATH`: Path to your dataset
- `BINARY_CLASSIFICATION`: True for binary, False for multi-class
- `EPOCHS`: Number of training epochs
- `BATCH_SIZE`: Batch size for training

### 3. Run Training

Execute the main training script:
```bash
python main_train.py
```

This will:
1. Load and preprocess the dataset
2. Train all three models (CNN, RNN-LSTM, Hybrid)
3. Evaluate models on test data
4. Generate performance metrics and visualizations
5. Save trained models and results

### 4. View Results

After training, check the `results/` directory for:
- Training history plots
- Confusion matrices
- ROC curves
- Performance metrics (CSV files)
- Model comparison charts

Trained models are saved in `models/saved/`

## Model Architectures

### CNN Model
- Input layer with reshaping for 1D convolution
- Three convolutional blocks with batch normalization and max pooling
- Dropout layers for regularization
- Dense layers for classification
- Binary or multi-class output

### RNN-LSTM Model
- Input layer with sequence reshaping
- Three LSTM layers with dropout and recurrent dropout
- Batch normalization
- Dense layers for classification
- Binary or multi-class output

### Hybrid CNN-LSTM Model
- CNN layers for spatial feature extraction
- LSTM layers for temporal pattern learning
- Combined architecture leveraging both approaches
- Dense layers for final classification
- Binary or multi-class output

## Performance Metrics

The system evaluates models using:

- **Accuracy:** Overall correctness
- **Precision:** Accuracy of attack predictions
- **Recall (Detection Rate):** Ability to detect actual attacks
- **F1-Score:** Harmonic mean of precision and recall
- **AUC-ROC:** Area under the ROC curve
- **False Positive Rate:** Normal traffic incorrectly flagged
- **False Negative Rate:** Attacks missed by the system

## Dataset Information

### NSL-KDD Dataset
- Improved version of KDD Cup 99
- Contains various attack types
- Suitable for binary and multi-class classification

### CICIDS2017 Dataset
- Modern network traffic dataset
- 80+ extracted features
- Attack types: DoS, DDoS, Brute Force, Web Attack, Infiltration, Botnet
- 5 days of captured traffic (July 3-7, 2017)

## Customization

### Adding New Models

1. Create a new model file in `models/`
2. Implement the model class with required methods:
   - `build_model()`
   - `compile_model()`
   - `train()`
   - `evaluate()`
   - `predict()`

3. Import and integrate in `main_train.py`

### Custom Preprocessing

Modify `utils/data_preprocessing.py` to add custom preprocessing steps:
- Feature engineering
- Data augmentation
- Custom normalization techniques

## Troubleshooting

### GPU Not Detected
- Verify CUDA installation: `nvidia-smi`
- Check TensorFlow GPU support: `tf.config.list_physical_devices('GPU')`
- Reinstall TensorFlow with GPU support

### Out of Memory Errors
- Reduce batch size
- Reduce model complexity
- Use gradient accumulation
- Enable mixed precision training

### Poor Model Performance
- Increase training epochs
- Adjust learning rate
- Try different model architectures
- Check data quality and preprocessing
- Ensure balanced dataset

## Citation

If you use this project in your research, please cite:

```
Deep Learning-Based Intrusion Detection System
Capstone Project, 2025
```

## License

This project is developed for educational purposes as part of a capstone project.

## Authors

Capstone Project Team

## Acknowledgments

- NSL-KDD Dataset providers
- Canadian Institute for Cybersecurity (CICIDS2017)
- TensorFlow and Keras development teams
- Open-source community

## Contact

For questions or issues, please open an issue in the project repository.

---

**Note:** This is a capstone project implementation. For production deployment, additional security hardening, real-time processing capabilities, and integration with network infrastructure would be required.

