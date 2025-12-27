"""
Main Training Script for Deep Learning-Based Intrusion Detection System
Author: Capstone Project Team
Description: Complete pipeline for training and evaluating CNN, RNN-LSTM, and Hybrid models
"""

import os
import sys
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_preprocessing import DataPreprocessor, get_dataset_info
from models.cnn_model import CNNModel
from models.rnn_lstm_model import RNNLSTMModel
from models.hybrid_cnn_lstm_model import HybridCNNLSTMModel
from utils.evaluation import (
    plot_training_history, plot_confusion_matrix, plot_roc_curve,
    calculate_metrics, print_metrics, generate_classification_report,
    compare_models, save_metrics_to_csv
)


def main():
    """
    Main function to run the complete training and evaluation pipeline.
    """
    print("\n" + "="*80)
    print(" "*15 + "DEEP LEARNING-BASED INTRUSION DETECTION SYSTEM")
    print(" "*25 + "Capstone Project")
    print("="*80 + "\n")
    
    # Configuration
    DATASET_PATH = 'data/dataset.csv'  # Update with actual dataset path
    RESULTS_DIR = 'results'
    MODELS_DIR = 'models/saved'
    BINARY_CLASSIFICATION = True
    EPOCHS = 50
    BATCH_SIZE = 128
    
    # Create directories
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # ========== DATA PREPROCESSING ==========
    print("\n" + "="*80)
    print("STEP 1: DATA PREPROCESSING")
    print("="*80 + "\n")
    
    preprocessor = DataPreprocessor(DATASET_PATH, label_column='Label')
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_pipeline(
        binary=BINARY_CLASSIFICATION
    )
    
    get_dataset_info(X_train, X_val, X_test, y_train, y_val, y_test)
    
    input_shape = (X_train.shape[1],)
    num_classes = 1 if BINARY_CLASSIFICATION else len(np.unique(y_train))
    
    # ========== MODEL TRAINING ==========
    print("\n" + "="*80)
    print("STEP 2: MODEL TRAINING")
    print("="*80 + "\n")
    
    results = {}
    
    # Train CNN Model
    print("\n>>> Training CNN Model...")
    cnn_model = CNNModel(input_shape=input_shape, num_classes=num_classes)
    cnn_model.compile_model(learning_rate=0.001)
    cnn_model.summary()
    
    cnn_history = cnn_model.train(
        X_train, y_train, X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        model_path=os.path.join(MODELS_DIR, 'best_cnn_model.h5')
    )
    
    # Plot CNN training history
    plot_training_history(
        cnn_history,
        'CNN Model',
        save_path=os.path.join(RESULTS_DIR, 'cnn_training_history.png')
    )
    
    # Train RNN-LSTM Model
    print("\n>>> Training RNN-LSTM Model...")
    # Adjust input for LSTM (ensure divisible by sequence length)
    sequence_length = 10
    feature_dim = X_train.shape[1]
    
    # Pad features if necessary
    if feature_dim % sequence_length != 0:
        pad_size = sequence_length - (feature_dim % sequence_length)
        X_train_lstm = np.pad(X_train, ((0, 0), (0, pad_size)), mode='constant')
        X_val_lstm = np.pad(X_val, ((0, 0), (0, pad_size)), mode='constant')
        X_test_lstm = np.pad(X_test, ((0, 0), (0, pad_size)), mode='constant')
        lstm_input_shape = (X_train_lstm.shape[1],)
    else:
        X_train_lstm = X_train
        X_val_lstm = X_val
        X_test_lstm = X_test
        lstm_input_shape = input_shape
    
    lstm_model = RNNLSTMModel(
        input_shape=lstm_input_shape,
        num_classes=num_classes,
        sequence_length=sequence_length
    )
    lstm_model.compile_model(learning_rate=0.001)
    lstm_model.summary()
    
    lstm_history = lstm_model.train(
        X_train_lstm, y_train, X_val_lstm, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        model_path=os.path.join(MODELS_DIR, 'best_lstm_model.h5')
    )
    
    # Plot LSTM training history
    plot_training_history(
        lstm_history,
        'RNN-LSTM Model',
        save_path=os.path.join(RESULTS_DIR, 'lstm_training_history.png')
    )
    
    # Train Hybrid CNN-LSTM Model
    print("\n>>> Training Hybrid CNN-LSTM Model...")
    hybrid_model = HybridCNNLSTMModel(
        input_shape=input_shape,
        num_classes=num_classes,
        sequence_length=sequence_length
    )
    hybrid_model.compile_model(learning_rate=0.001)
    hybrid_model.summary()
    
    hybrid_history = hybrid_model.train(
        X_train, y_train, X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        model_path=os.path.join(MODELS_DIR, 'best_hybrid_model.h5')
    )
    
    # Plot Hybrid training history
    plot_training_history(
        hybrid_history,
        'Hybrid CNN-LSTM Model',
        save_path=os.path.join(RESULTS_DIR, 'hybrid_training_history.png')
    )
    
    # ========== MODEL EVALUATION ==========
    print("\n" + "="*80)
    print("STEP 3: MODEL EVALUATION")
    print("="*80 + "\n")
    
    # Evaluate CNN Model
    print("\n>>> Evaluating CNN Model...")
    cnn_metrics_keras = cnn_model.evaluate(X_test, y_test)
    y_pred_cnn = cnn_model.predict(X_test)
    y_pred_proba_cnn = cnn_model.model.predict(X_test).flatten()
    
    cnn_metrics = calculate_metrics(y_test, y_pred_cnn, y_pred_proba_cnn)
    print_metrics(cnn_metrics, 'CNN Model')
    generate_classification_report(y_test, y_pred_cnn, 'CNN Model')
    
    plot_confusion_matrix(
        y_test, y_pred_cnn, 'CNN Model',
        save_path=os.path.join(RESULTS_DIR, 'cnn_confusion_matrix.png')
    )
    plot_roc_curve(
        y_test, y_pred_proba_cnn, 'CNN Model',
        save_path=os.path.join(RESULTS_DIR, 'cnn_roc_curve.png')
    )
    
    results['CNN'] = cnn_metrics
    save_metrics_to_csv(cnn_metrics, 'CNN', os.path.join(RESULTS_DIR, 'cnn_metrics.csv'))
    
    # Evaluate RNN-LSTM Model
    print("\n>>> Evaluating RNN-LSTM Model...")
    lstm_metrics_keras = lstm_model.evaluate(X_test_lstm, y_test)
    y_pred_lstm = lstm_model.predict(X_test_lstm)
    y_pred_proba_lstm = lstm_model.model.predict(X_test_lstm).flatten()
    
    lstm_metrics = calculate_metrics(y_test, y_pred_lstm, y_pred_proba_lstm)
    print_metrics(lstm_metrics, 'RNN-LSTM Model')
    generate_classification_report(y_test, y_pred_lstm, 'RNN-LSTM Model')
    
    plot_confusion_matrix(
        y_test, y_pred_lstm, 'RNN-LSTM Model',
        save_path=os.path.join(RESULTS_DIR, 'lstm_confusion_matrix.png')
    )
    plot_roc_curve(
        y_test, y_pred_proba_lstm, 'RNN-LSTM Model',
        save_path=os.path.join(RESULTS_DIR, 'lstm_roc_curve.png')
    )
    
    results['RNN-LSTM'] = lstm_metrics
    save_metrics_to_csv(lstm_metrics, 'RNN-LSTM', os.path.join(RESULTS_DIR, 'lstm_metrics.csv'))
    
    # Evaluate Hybrid CNN-LSTM Model
    print("\n>>> Evaluating Hybrid CNN-LSTM Model...")
    hybrid_metrics_keras = hybrid_model.evaluate(X_test, y_test)
    y_pred_hybrid = hybrid_model.predict(X_test)
    y_pred_proba_hybrid = hybrid_model.model.predict(X_test).flatten()
    
    hybrid_metrics = calculate_metrics(y_test, y_pred_hybrid, y_pred_proba_hybrid)
    print_metrics(hybrid_metrics, 'Hybrid CNN-LSTM Model')
    generate_classification_report(y_test, y_pred_hybrid, 'Hybrid CNN-LSTM Model')
    
    plot_confusion_matrix(
        y_test, y_pred_hybrid, 'Hybrid CNN-LSTM Model',
        save_path=os.path.join(RESULTS_DIR, 'hybrid_confusion_matrix.png')
    )
    plot_roc_curve(
        y_test, y_pred_proba_hybrid, 'Hybrid CNN-LSTM Model',
        save_path=os.path.join(RESULTS_DIR, 'hybrid_roc_curve.png')
    )
    
    results['Hybrid CNN-LSTM'] = hybrid_metrics
    save_metrics_to_csv(hybrid_metrics, 'Hybrid CNN-LSTM', os.path.join(RESULTS_DIR, 'hybrid_metrics.csv'))
    
    # ========== MODEL COMPARISON ==========
    print("\n" + "="*80)
    print("STEP 4: MODEL COMPARISON")
    print("="*80 + "\n")
    
    compare_models(
        results,
        save_path=os.path.join(RESULTS_DIR, 'model_comparison.png')
    )
    
    print("\n" + "="*80)
    print(" "*20 + "TRAINING AND EVALUATION COMPLETED")
    print("="*80 + "\n")
    print(f"All results saved to: {RESULTS_DIR}")
    print(f"All models saved to: {MODELS_DIR}")
    print("\n")


if __name__ == "__main__":
    main()

