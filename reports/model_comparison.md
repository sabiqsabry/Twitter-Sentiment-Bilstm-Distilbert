# Model Comparison Table

| Model | Val F1 | Test Acc | Test P | Test R | Test F1 | ROC-AUC | PR-AUC | Params (M) | Train Time (s) | Notes |
|-------|---------|----------|---------|---------|---------|---------|---------|-------------|----------------|-------|
| BiLSTM (baseline) | N/A | 0.8235 | 0.8235 | 0.8235 | 0.8235 | N/A | N/A | 0.5 | N/A | Baseline BiLSTM with GloVe embeddings |
| RNN (tuned) | N/A | 0.8243 | 0.8244 | 0.8243 | 0.8243 | N/A | N/A | 0.5 | N/A | Tuned bilstm with optimized hyperparameters |
| DistilBERT (v2 splits) | N/A | 0.9046 | 0.9050 | 0.9046 | 0.9046 | 0.9652 | -0.9674 | 66.0 | N/A | Fine-tuned DistilBERT (training results available) |
