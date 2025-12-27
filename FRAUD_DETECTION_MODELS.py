"""
Financial Fraud Detection Models
Deep Learning architectures for banking fraud detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import pandas as pd

# ============================================================================
# 1. CNN Model for Fraud Detection
# ============================================================================

class CNNFraudDetector(nn.Module):
    """
    Convolutional Neural Network for fraud detection
    Captures local patterns in transaction features
    """
    def __init__(self, input_size=30):
        super(CNNFraudDetector, self).__init__()
        
        # Reshape input for Conv1D (batch, channels, length)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Fully connected layers
        self.fc1 = nn.Linear(32, 64)
        self.relu3 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch_size, input_size)
        # Reshape for Conv1D: (batch_size, 1, input_size)
        x = x.unsqueeze(1)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.sigmoid(x)
        
        return x


# ============================================================================
# 2. LSTM Model for Fraud Detection
# ============================================================================

class LSTMFraudDetector(nn.Module):
    """
    Long Short-Term Memory network for fraud detection
    Captures temporal dependencies in transaction sequences
    """
    def __init__(self, input_size=30, hidden_size=128):
        super(LSTMFraudDetector, self).__init__()
        
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden_size, 
                            batch_first=True, return_sequences=True)
        self.dropout1 = nn.Dropout(0.3)
        
        self.lstm2 = nn.LSTM(input_size=hidden_size, hidden_size=64, 
                            batch_first=True, return_sequences=False)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc1 = nn.Linear(64, 32)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch_size, input_size)
        # Reshape for LSTM: (batch_size, sequence_length=1, input_size)
        x = x.unsqueeze(1)
        
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout3(x)
        
        x = self.fc2(x)
        x = self.sigmoid(x)
        
        return x


# ============================================================================
# 3. Hybrid CNN-LSTM Model for Fraud Detection
# ============================================================================

class HybridCNNLSTMFraudDetector(nn.Module):
    """
    Hybrid CNN-LSTM network for fraud detection
    Combines feature extraction (CNN) with temporal modeling (LSTM)
    """
    def __init__(self, input_size=30):
        super(HybridCNNLSTMFraudDetector, self).__init__()
        
        # CNN Feature Extraction
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        # LSTM Temporal Modeling
        self.lstm1 = nn.LSTM(input_size=32, hidden_size=128, 
                            batch_first=True, return_sequences=True)
        self.dropout1 = nn.Dropout(0.3)
        
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=64, 
                            batch_first=True, return_sequences=False)
        self.dropout2 = nn.Dropout(0.3)
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(64, 64)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch_size, input_size)
        
        # CNN Feature Extraction
        x = x.unsqueeze(1)  # (batch_size, 1, input_size)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # Reshape for LSTM: (batch_size, sequence_length, features)
        x = x.transpose(1, 2)  # (batch_size, features, sequence_length)
        
        # LSTM Temporal Modeling
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        
        # Fully Connected Layers
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.dropout3(x)
        
        x = self.fc2(x)
        x = self.sigmoid(x)
        
        return x


# ============================================================================
# 4. Model Training Function
# ============================================================================

def train_model(model, train_loader, val_loader, epochs=50, learning_rate=0.001, device='cpu'):
    """
    Train fraud detection model
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        device: 'cpu' or 'cuda'
    
    Returns:
        Training history with losses and metrics
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCELoss()
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': [],
        'val_auc': []
    }
    
    best_val_auc = 0
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch.unsqueeze(1))
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch.unsqueeze(1))
                val_loss += loss.item()
                
                all_preds.extend(y_pred.cpu().numpy().flatten())
                all_labels.extend(y_batch.cpu().numpy().flatten())
        
        val_loss /= len(val_loader)
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Calculate metrics
        val_accuracy = accuracy_score(all_labels, (all_preds > 0.5).astype(int))
        val_precision = precision_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0)
        val_recall = recall_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0)
        val_f1 = f1_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0)
        val_auc = roc_auc_score(all_labels, all_preds)
        
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)
        
        # Early stopping
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
    
    return history


# ============================================================================
# 5. Model Evaluation Function
# ============================================================================

def evaluate_model(model, test_loader, device='cpu'):
    """
    Evaluate model on test set
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            
            all_preds.extend(y_pred.cpu().numpy().flatten())
            all_labels.extend(y_batch.cpu().numpy().flatten())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, (all_preds > 0.5).astype(int))
    precision = precision_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0)
    recall = recall_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0)
    f1 = f1_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0)
    auc = roc_auc_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, (all_preds > 0.5).astype(int))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels
    }


# ============================================================================
# 6. Example Usage
# ============================================================================

if __name__ == "__main__":
    print("Financial Fraud Detection Models")
    print("=" * 50)
    
    # Create dummy data for demonstration
    X_train = torch.randn(1000, 30)
    y_train = torch.randint(0, 2, (1000,)).float()
    
    X_val = torch.randn(200, 30)
    y_val = torch.randint(0, 2, (200,)).float()
    
    X_test = torch.randn(200, 30)
    y_test = torch.randint(0, 2, (200,)).float()
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=32)
    
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    # Train models
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    print("Training CNN Model...")
    cnn_model = CNNFraudDetector(input_size=30)
    cnn_history = train_model(cnn_model, train_loader, val_loader, epochs=20, device=device)
    cnn_results = evaluate_model(cnn_model, test_loader, device=device)
    print(f"CNN Test AUC: {cnn_results['auc']:.4f}\n")
    
    print("Training LSTM Model...")
    lstm_model = LSTMFraudDetector(input_size=30)
    lstm_history = train_model(lstm_model, train_loader, val_loader, epochs=20, device=device)
    lstm_results = evaluate_model(lstm_model, test_loader, device=device)
    print(f"LSTM Test AUC: {lstm_results['auc']:.4f}\n")
    
    print("Training Hybrid CNN-LSTM Model...")
    hybrid_model = HybridCNNLSTMFraudDetector(input_size=30)
    hybrid_history = train_model(hybrid_model, train_loader, val_loader, epochs=20, device=device)
    hybrid_results = evaluate_model(hybrid_model, test_loader, device=device)
    print(f"Hybrid Test AUC: {hybrid_results['auc']:.4f}\n")
    
    print("Model Comparison:")
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'AUC':<12}")
    print("-" * 68)
    print(f"{'CNN':<20} {cnn_results['accuracy']:<12.4f} {cnn_results['precision']:<12.4f} "
          f"{cnn_results['recall']:<12.4f} {cnn_results['f1']:<12.4f} {cnn_results['auc']:<12.4f}")
    print(f"{'LSTM':<20} {lstm_results['accuracy']:<12.4f} {lstm_results['precision']:<12.4f} "
          f"{lstm_results['recall']:<12.4f} {lstm_results['f1']:<12.4f} {lstm_results['auc']:<12.4f}")
    print(f"{'Hybrid CNN-LSTM':<20} {hybrid_results['accuracy']:<12.4f} {hybrid_results['precision']:<12.4f} "
          f"{hybrid_results['recall']:<12.4f} {hybrid_results['f1']:<12.4f} {hybrid_results['auc']:<12.4f}")

