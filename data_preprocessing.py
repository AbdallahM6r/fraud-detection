"""
Data Preprocessing Utilities for Intrusion Detection System
Author: Capstone Project Team
Description: This module provides functions for loading, cleaning, normalizing, and encoding network traffic data.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    A class for preprocessing network intrusion detection datasets.
    """
    
    def __init__(self, dataset_path, label_column='Label'):
        """
        Initialize the DataPreprocessor.
        
        Args:
            dataset_path (str): Path to the dataset CSV file
            label_column (str): Name of the label column
        """
        self.dataset_path = dataset_path
        self.label_column = label_column
        self.scaler = MinMaxScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        
    def load_data(self):
        """
        Load the dataset from CSV file.
        
        Returns:
            pd.DataFrame: Loaded dataset
        """
        print(f"Loading dataset from {self.dataset_path}...")
        df = pd.read_csv(self.dataset_path)
        print(f"Dataset loaded successfully. Shape: {df.shape}")
        return df
    
    def clean_data(self, df):
        """
        Clean the dataset by handling missing values and removing duplicates.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        print("Cleaning data...")
        initial_shape = df.shape
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values
        df = df.dropna()
        
        # Replace infinite values with NaN and then drop
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        
        print(f"Data cleaned. Shape changed from {initial_shape} to {df.shape}")
        return df
    
    def encode_labels(self, df, binary=True):
        """
        Encode labels for classification.
        
        Args:
            df (pd.DataFrame): Input dataframe
            binary (bool): If True, perform binary classification (Normal vs Attack)
                          If False, perform multi-class classification
            
        Returns:
            pd.DataFrame: Dataframe with encoded labels
        """
        print("Encoding labels...")
        
        if binary:
            # Binary classification: Normal (0) vs Attack (1)
            df[self.label_column] = df[self.label_column].apply(
                lambda x: 0 if x.lower() in ['normal', 'benign'] else 1
            )
        else:
            # Multi-class classification
            df[self.label_column] = self.label_encoder.fit_transform(df[self.label_column])
        
        print(f"Labels encoded. Unique classes: {df[self.label_column].nunique()}")
        return df
    
    def normalize_features(self, X_train, X_val, X_test):
        """
        Normalize features using Min-Max scaling.
        
        Args:
            X_train (np.ndarray): Training features
            X_val (np.ndarray): Validation features
            X_test (np.ndarray): Testing features
            
        Returns:
            tuple: Normalized (X_train, X_val, X_test)
        """
        print("Normalizing features...")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("Features normalized successfully.")
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def split_data(self, df, test_size=0.15, val_size=0.15, random_state=42):
        """
        Split data into training, validation, and testing sets.
        
        Args:
            df (pd.DataFrame): Input dataframe
            test_size (float): Proportion of data for testing
            val_size (float): Proportion of remaining data for validation
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        print("Splitting data into train, validation, and test sets...")
        
        # Separate features and labels
        X = df.drop(columns=[self.label_column])
        y = df[self.label_column]
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: separate validation set from remaining data
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
        )
        
        print(f"Train set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def preprocess_pipeline(self, binary=True):
        """
        Complete preprocessing pipeline.
        
        Args:
            binary (bool): Binary or multi-class classification
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Load data
        df = self.load_data()
        
        # Clean data
        df = self.clean_data(df)
        
        # Encode labels
        df = self.encode_labels(df, binary=binary)
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(df)
        
        # Normalize features
        X_train, X_val, X_test = self.normalize_features(
            X_train.values, X_val.values, X_test.values
        )
        
        return X_train, X_val, X_test, y_train.values, y_val.values, y_test.values


def get_dataset_info(X_train, X_val, X_test, y_train, y_val, y_test):
    """
    Display information about the preprocessed datasets.
    
    Args:
        X_train, X_val, X_test: Feature arrays
        y_train, y_val, y_test: Label arrays
    """
    print("\n" + "="*60)
    print("DATASET INFORMATION")
    print("="*60)
    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Validation set: {X_val.shape[0]} samples, {X_val.shape[1]} features")
    print(f"Testing set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"\nClass distribution in training set:")
    unique, counts = np.unique(y_train, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"  Class {label}: {count} samples ({count/len(y_train)*100:.2f}%)")
    print("="*60 + "\n")

