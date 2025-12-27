"""
Recurrent Neural Network (RNN) - LSTM Model for Intrusion Detection
Author: Capstone Project Team
Description: Implementation of LSTM for sequential network traffic classification
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np


class RNNLSTMModel:
    """
    LSTM-based Recurrent Neural Network for intrusion detection.
    """
    
    def __init__(self, input_shape, num_classes=1, sequence_length=10):
        """
        Initialize the RNN-LSTM model.
        
        Args:
            input_shape (tuple): Shape of input features (num_features,)
            num_classes (int): Number of output classes (1 for binary, >1 for multi-class)
            sequence_length (int): Length of sequence for LSTM
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build the RNN-LSTM architecture.
        
        Returns:
            keras.Model: Compiled LSTM model
        """
        model = models.Sequential([
            # Reshape input for LSTM (add time step dimension)
            layers.Reshape((self.sequence_length, self.input_shape[0] // self.sequence_length), 
                          input_shape=self.input_shape),
            
            # First LSTM Layer
            layers.LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            layers.BatchNormalization(),
            
            # Second LSTM Layer
            layers.LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            layers.BatchNormalization(),
            
            # Third LSTM Layer
            layers.LSTM(32, dropout=0.3, recurrent_dropout=0.3),
            layers.BatchNormalization(),
            
            # Dense Layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.5),
            
            # Output Layer
            layers.Dense(
                self.num_classes if self.num_classes > 1 else 1,
                activation='softmax' if self.num_classes > 1 else 'sigmoid'
            )
        ])
        
        self.model = model
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model with optimizer and loss function.
        
        Args:
            learning_rate (float): Learning rate for optimizer
        """
        if self.model is None:
            self.build_model()
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        if self.num_classes > 1:
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        else:
            loss = 'binary_crossentropy'
            metrics = ['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        print("RNN-LSTM Model compiled successfully.")
        
    def get_callbacks(self, model_path='best_lstm_model.h5'):
        """
        Get training callbacks.
        
        Args:
            model_path (str): Path to save the best model
            
        Returns:
            list: List of callbacks
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=128, model_path='best_lstm_model.h5'):
        """
        Train the RNN-LSTM model.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            X_val (np.ndarray): Validation features
            y_val (np.ndarray): Validation labels
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            model_path (str): Path to save the best model
            
        Returns:
            keras.callbacks.History: Training history
        """
        if self.model is None:
            self.compile_model()
        
        print("\n" + "="*60)
        print("TRAINING RNN-LSTM MODEL")
        print("="*60)
        
        callbacks = self.get_callbacks(model_path)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\nRNN-LSTM Model training completed.")
        return self.history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        print("\n" + "="*60)
        print("EVALUATING RNN-LSTM MODEL")
        print("="*60)
        
        results = self.model.evaluate(X_test, y_test, verbose=1)
        
        metrics_dict = {}
        for i, metric_name in enumerate(self.model.metrics_names):
            metrics_dict[metric_name] = results[i]
            print(f"{metric_name}: {results[i]:.4f}")
        
        return metrics_dict
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Predictions
        """
        predictions = self.model.predict(X)
        
        if self.num_classes > 1:
            return np.argmax(predictions, axis=1)
        else:
            return (predictions > 0.5).astype(int).flatten()
    
    def summary(self):
        """
        Print model summary.
        """
        if self.model is None:
            self.build_model()
        return self.model.summary()
    
    def save_model(self, filepath):
        """
        Save the model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

