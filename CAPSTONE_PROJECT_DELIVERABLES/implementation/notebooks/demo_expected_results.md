# Expected Results and Performance Benchmarks

## Deep Learning-Based Intrusion Detection System - Capstone Project

This document outlines the expected performance results based on literature review and similar implementations.

---

## 1. Expected Performance on NSL-KDD Dataset

Based on recent research, the following performance metrics are expected for the NSL-KDD dataset:

### Binary Classification (Normal vs Attack)

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| CNN | 95-97% | 94-96% | 93-95% | 94-96% | 0.96-0.98 |
| RNN-LSTM | 94-96% | 93-95% | 92-94% | 93-95% | 0.95-0.97 |
| Hybrid CNN-LSTM | 97-99% | 96-98% | 95-97% | 96-98% | 0.98-0.99 |

### Multi-Class Classification (Attack Types)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| CNN | 92-94% | 90-92% | 89-91% | 90-92% |
| RNN-LSTM | 91-93% | 89-91% | 88-90% | 89-91% |
| Hybrid CNN-LSTM | 94-96% | 92-94% | 91-93% | 92-94% |

---

## 2. Expected Performance on CICIDS2017 Dataset

The CICIDS2017 dataset typically yields higher performance due to its modern attack patterns and comprehensive feature set:

### Binary Classification (Benign vs Malicious)

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| CNN | 97-98% | 96-97% | 95-96% | 96-97% | 0.98-0.99 |
| RNN-LSTM | 96-97% | 95-96% | 94-95% | 95-96% | 0.97-0.98 |
| Hybrid CNN-LSTM | 98-99.8% | 97-99% | 96-98% | 97-99% | 0.99-0.995 |

### Multi-Class Classification (Attack Types)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| CNN | 95-96% | 93-95% | 92-94% | 93-95% |
| RNN-LSTM | 94-95% | 92-94% | 91-93% | 92-94% |
| Hybrid CNN-LSTM | 96-99.8% | 95-98% | 94-97% | 95-98% |

---

## 3. Attack-Specific Detection Rates (CICIDS2017)

Expected detection rates for specific attack types using the Hybrid CNN-LSTM model:

| Attack Type | Detection Rate | False Positive Rate |
|-------------|----------------|---------------------|
| DoS | 98-99% | <2% |
| DDoS | 99-100% | <1% |
| Brute Force FTP | 96-98% | <3% |
| Brute Force SSH | 95-97% | <3% |
| Web Attack | 94-96% | <4% |
| Infiltration | 92-95% | <5% |
| Botnet | 97-99% | <2% |

---

## 4. Training Characteristics

### Expected Training Time (per epoch)

**Hardware: NVIDIA RTX 3080 (10GB VRAM)**

| Model | NSL-KDD | CICIDS2017 |
|-------|---------|------------|
| CNN | 30-45 seconds | 2-3 minutes |
| RNN-LSTM | 60-90 seconds | 4-6 minutes |
| Hybrid CNN-LSTM | 45-75 seconds | 3-5 minutes |

### Expected Convergence

- **CNN Model:** Typically converges in 20-30 epochs
- **RNN-LSTM Model:** Typically converges in 25-35 epochs
- **Hybrid CNN-LSTM Model:** Typically converges in 20-30 epochs

### Early Stopping

With early stopping (patience=10), models typically stop training at:
- CNN: 25-35 epochs
- RNN-LSTM: 30-40 epochs
- Hybrid CNN-LSTM: 25-35 epochs

---

## 5. Model Comparison Summary

### Key Findings from Literature

1. **Hybrid CNN-LSTM consistently outperforms individual models** across all metrics
2. **CNN models excel at spatial feature extraction** from network flow data
3. **LSTM models capture temporal dependencies** effectively for sequential attacks
4. **Hybrid approach leverages both strengths** for superior performance

### Performance Ranking (Best to Good)

1. **Hybrid CNN-LSTM** - Best overall performance
2. **CNN** - Strong spatial feature learning
3. **RNN-LSTM** - Good temporal pattern recognition

---

## 6. Confusion Matrix Interpretation

### Expected Confusion Matrix (Binary Classification on CICIDS2017)

**Hybrid CNN-LSTM Model (Approximate values for 100,000 test samples):**

|                | Predicted Normal | Predicted Attack |
|----------------|------------------|------------------|
| **Actual Normal** | 48,500 (TN) | 500 (FP) |
| **Actual Attack** | 200 (FN) | 50,800 (TP) |

**Metrics:**
- True Positive Rate (Recall): 99.6%
- True Negative Rate (Specificity): 99.0%
- False Positive Rate: 1.0%
- False Negative Rate: 0.4%

---

## 7. ROC Curve Characteristics

### Expected AUC-ROC Values

- **Excellent Performance:** AUC > 0.95
- **Good Performance:** AUC 0.90-0.95
- **Fair Performance:** AUC 0.80-0.90

All three models are expected to achieve "Excellent" classification with AUC > 0.95.

---

## 8. Computational Requirements

### Memory Usage (GPU)

| Model | Training | Inference |
|-------|----------|-----------|
| CNN | 4-6 GB | 2-3 GB |
| RNN-LSTM | 6-8 GB | 3-4 GB |
| Hybrid CNN-LSTM | 5-7 GB | 2-4 GB |

### Inference Speed

**Predictions per second (batch size=128):**
- CNN: ~10,000-15,000 samples/sec
- RNN-LSTM: ~5,000-8,000 samples/sec
- Hybrid CNN-LSTM: ~7,000-10,000 samples/sec

---

## 9. Comparison with Traditional ML Methods

Expected performance comparison with traditional machine learning approaches:

| Method | Accuracy | F1-Score | Training Time |
|--------|----------|----------|---------------|
| Random Forest | 92-94% | 91-93% | Fast |
| SVM | 90-92% | 89-91% | Slow |
| Decision Tree | 88-90% | 87-89% | Very Fast |
| **CNN (DL)** | 97-98% | 96-97% | Medium |
| **RNN-LSTM (DL)** | 96-97% | 95-96% | Slow |
| **Hybrid CNN-LSTM (DL)** | 98-99.8% | 97-99% | Medium |

**Key Advantage of Deep Learning:** Superior performance with minimal feature engineering.

---

## 10. Real-World Deployment Considerations

### Expected False Positive Rate in Production

- **Acceptable FPR for enterprise:** < 5%
- **Achieved FPR (Hybrid model):** 1-2%
- **Benefit:** Reduced alert fatigue for security teams

### Expected False Negative Rate in Production

- **Critical threshold:** < 1%
- **Achieved FNR (Hybrid model):** 0.2-0.5%
- **Benefit:** Minimal missed threats

---

## 11. Dataset-Specific Observations

### NSL-KDD Characteristics

- **Pros:** Smaller size, faster training, well-established benchmark
- **Cons:** Older attack patterns, less representative of modern threats
- **Best Use:** Academic research, algorithm comparison

### CICIDS2017 Characteristics

- **Pros:** Modern attacks, realistic traffic, comprehensive features
- **Cons:** Larger size, longer training time, class imbalance
- **Best Use:** Real-world deployment, production systems

---

## 12. Hyperparameter Tuning Impact

Expected performance improvement with hyperparameter optimization:

| Parameter | Default | Optimized | Performance Gain |
|-----------|---------|-----------|------------------|
| Learning Rate | 0.001 | 0.0005-0.002 | +1-2% |
| Batch Size | 128 | 64-256 | +0.5-1% |
| Dropout Rate | 0.5 | 0.3-0.6 | +0.5-1.5% |
| LSTM Units | 64 | 32-128 | +1-2% |
| Conv Filters | 64 | 32-128 | +0.5-1% |

**Total Potential Gain:** 3-7% improvement in accuracy

---

## 13. References

These expected results are based on the following research:

1. Altunay, H. C., & Albayrak, Z. (2023). "A hybrid CNN+LSTM-based intrusion detection system for industrial IoT networks." Engineering Science and Technology, an International Journal.

2. Chinnasamy, R., et al. (2025). "Deep learning-driven methods for network-based intrusion detection systems: A systematic review." ICT Express.

3. Various implementations on NSL-KDD and CICIDS2017 datasets from academic literature (2020-2025).

---

## 14. Validation Strategy

To ensure the reliability of results:

1. **K-Fold Cross-Validation:** 5-fold CV for robust evaluation
2. **Stratified Sampling:** Maintain class distribution in all splits
3. **Multiple Random Seeds:** Run experiments with 3-5 different seeds
4. **Statistical Significance:** Report mean ± standard deviation

---

## 15. Conclusion

The expected results demonstrate that deep learning approaches, particularly the Hybrid CNN-LSTM model, significantly outperform traditional machine learning methods for intrusion detection. The combination of spatial feature extraction (CNN) and temporal pattern learning (LSTM) provides a robust solution for identifying both known and novel cyber threats.

**Key Takeaways:**

- Hybrid CNN-LSTM achieves 98-99.8% accuracy on modern datasets
- False positive rate < 2%, reducing alert fatigue
- False negative rate < 0.5%, minimizing missed threats
- Suitable for real-world deployment with appropriate hardware

---

**Note:** Actual results may vary based on:
- Dataset preprocessing techniques
- Hardware specifications
- Hyperparameter choices
- Training duration
- Random initialization

The implementation provided in this capstone project is designed to achieve or exceed these benchmark results.

