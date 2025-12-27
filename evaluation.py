"""
Evaluation Utilities for Intrusion Detection System
Author: Capstone Project Team
Description: Functions for evaluating model performance and generating visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, roc_auc_score
)
import pandas as pd


def plot_training_history(history, model_name, save_path=None):
    """
    Plot training and validation metrics over epochs.
    
    Args:
        history: Keras training history object
        model_name (str): Name of the model
        save_path (str): Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0].set_title(f'{model_name} - Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_title(f'{model_name} - Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name, class_names=None, save_path=None):
    """
    Plot confusion matrix.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        model_name (str): Name of the model
        class_names (list): List of class names
        save_path (str): Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=class_names if class_names else ['Normal', 'Attack'],
                yticklabels=class_names if class_names else ['Normal', 'Attack'],
                annot_kws={"size": 14})
    
    plt.title(f'{model_name} - Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=13)
    plt.xlabel('Predicted Label', fontsize=13)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.close()


def plot_roc_curve(y_true, y_pred_proba, model_name, save_path=None):
    """
    Plot ROC curve and calculate AUC.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred_proba (np.ndarray): Predicted probabilities
        model_name (str): Name of the model
        save_path (str): Path to save the plot
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=13)
    plt.ylabel('True Positive Rate', fontsize=13)
    plt.title(f'{model_name} - ROC Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    plt.close()
    
    return roc_auc


def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        y_pred_proba (np.ndarray): Predicted probabilities (optional)
        
    Returns:
        dict: Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1_score': f1_score(y_true, y_pred, average='binary')
    }
    
    if y_pred_proba is not None:
        metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
    
    # Calculate confusion matrix elements
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics['true_positives'] = tp
    metrics['true_negatives'] = tn
    metrics['false_positives'] = fp
    metrics['false_negatives'] = fn
    metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
    metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    return metrics


def print_metrics(metrics, model_name):
    """
    Print evaluation metrics in a formatted way.
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model
    """
    print("\n" + "="*60)
    print(f"{model_name} - EVALUATION METRICS")
    print("="*60)
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Precision:          {metrics['precision']:.4f}")
    print(f"Recall (TPR):       {metrics['recall']:.4f}")
    print(f"F1-Score:           {metrics['f1_score']:.4f}")
    
    if 'auc_roc' in metrics:
        print(f"AUC-ROC:            {metrics['auc_roc']:.4f}")
    
    print(f"\nConfusion Matrix Elements:")
    print(f"True Positives:     {metrics['true_positives']}")
    print(f"True Negatives:     {metrics['true_negatives']}")
    print(f"False Positives:    {metrics['false_positives']}")
    print(f"False Negatives:    {metrics['false_negatives']}")
    print(f"False Positive Rate: {metrics['false_positive_rate']:.4f}")
    print(f"False Negative Rate: {metrics['false_negative_rate']:.4f}")
    print("="*60 + "\n")


def generate_classification_report(y_true, y_pred, model_name, class_names=None):
    """
    Generate and print classification report.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        model_name (str): Name of the model
        class_names (list): List of class names
    """
    print("\n" + "="*60)
    print(f"{model_name} - CLASSIFICATION REPORT")
    print("="*60)
    
    report = classification_report(
        y_true, y_pred, 
        target_names=class_names if class_names else ['Normal', 'Attack'],
        digits=4
    )
    print(report)
    print("="*60 + "\n")


def compare_models(results_dict, save_path=None):
    """
    Compare performance of multiple models.
    
    Args:
        results_dict (dict): Dictionary with model names as keys and metrics as values
        save_path (str): Path to save the comparison plot
    """
    # Create comparison dataframe
    df = pd.DataFrame(results_dict).T
    
    # Select key metrics for comparison
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
    if 'auc_roc' in df.columns:
        metrics_to_plot.append('auc_roc')
    
    df_plot = df[metrics_to_plot]
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    df_plot.plot(kind='bar', ax=ax, width=0.8)
    
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Model', fontsize=13)
    ax.set_ylabel('Score', fontsize=13)
    ax.set_ylim([0, 1.05])
    ax.legend(title='Metrics', fontsize=11, title_fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to {save_path}")
    
    plt.close()
    
    # Print comparison table
    print("\n" + "="*80)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*80)
    print(df_plot.to_string())
    print("="*80 + "\n")


def save_metrics_to_csv(metrics, model_name, filepath):
    """
    Save metrics to CSV file.
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model
        filepath (str): Path to save the CSV file
    """
    df = pd.DataFrame([metrics])
    df.insert(0, 'model', model_name)
    
    df.to_csv(filepath, index=False)
    print(f"Metrics saved to {filepath}")

