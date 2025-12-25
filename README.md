# Twitter Sentiment Analysis with BiLSTM and DistilBERT

This project implements and compares two deep learning approaches for Twitter sentiment analysis: a **BiLSTM (Bidirectional Long Short-Term Memory)** baseline model with GloVe embeddings and a fine-tuned **DistilBERT** transformer model. This work is part of my **Deep Learning** module assignment.

## 📋 Overview

The goal of this project is to classify Twitter tweets as either **positive** or **negative** sentiment. The project uses the Sentiment140 dataset, which contains 1.6 million labeled tweets, and compares the performance of traditional RNN-based approaches (BiLSTM) with modern transformer-based models (DistilBERT).

## 🎯 Key Results

| Model | Test Accuracy | Test F1 | ROC-AUC | Parameters |
|-------|--------------|---------|---------|------------|
| **BiLSTM (baseline)** | 82.35% | 82.35% | N/A | 0.5M |
| **DistilBERT** | 90.46% | 90.46% | 0.9652 | 66.0M |

The DistilBERT model significantly outperforms the BiLSTM baseline, achieving approximately **8% higher accuracy** on the test set.

## 🏗️ Project Structure

```
.
├── train_baseline.py              # Training script for BiLSTM model
├── finetune_distilbert.py         # Training script for DistilBERT (subset)
├── train_distilbert_full.py       # Training script for DistilBERT (full dataset)
├── preprocess_data.py             # Data preprocessing utilities
├── evaluate_and_tune.py           # Model evaluation and hyperparameter tuning
├── setup_data.py                  # Dataset preparation and subset creation
├── submission.ipynb               # Main Jupyter notebook with complete workflow
├── tools/                         # Utility scripts
│   ├── bert_progress_probe.py
│   ├── fix_splits_and_reeval.py
│   └── progress_audit.py
├── reports/                       # Evaluation reports and model comparisons
└── README.md                      # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch
- Transformers (Hugging Face)
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

### Installation

1. Clone the repository:
```bash
git clone https://github.com/sabiqsabry/Twitter-Sentiment-Bilstm-Distilbert.git
cd Twitter-Sentiment-Bilstm-Distilbert
```

2. Install required packages:
```bash
pip install torch transformers datasets scikit-learn pandas numpy matplotlib seaborn requests
```

3. Download the Sentiment140 dataset:
   - The dataset can be obtained from [Sentiment140](http://help.sentiment140.com/for-students)
   - Place the dataset file in the project root directory
   - Alternatively, use the provided `setup_data.py` script to prepare a subset

### Data Preparation

To create a subset of the dataset for faster experimentation:

```bash
python setup_data.py --input training.1600000.processed.noemoticon.csv --subset-output sentiment140_subset.csv --subset-size 100000
```

## 📚 Usage

### Training BiLSTM Baseline

Train the BiLSTM model with GloVe embeddings:

```bash
python train_baseline.py --data sentiment140_subset.csv --epochs 5 --batch-size 256
```

The script will:
- Download and extract GloVe embeddings (if not present)
- Preprocess the text data
- Build vocabulary and embedding matrix
- Train the BiLSTM model
- Evaluate on test set
- Save model and generate reports

### Training DistilBERT

Train DistilBERT on a subset:

```bash
python finetune_distilbert.py --data sentiment140_subset.csv --epochs 3 --batch-size 16 --learning-rate 2e-5
```

Train DistilBERT on the full dataset:

```bash
python train_distilbert_full.py --data-file training.1600000.processed.noemoticon.csv --epochs 3 --batch-size 16
```

### Evaluation

Evaluate models and perform hyperparameter tuning:

```bash
python evaluate_and_tune.py
```

### Jupyter Notebook

For an interactive exploration of the complete workflow, open `submission.ipynb`:

```bash
jupyter notebook submission.ipynb
```

## 🔬 Methodology

### Data Preprocessing

The preprocessing pipeline includes:
- **URL removal**: Removing HTTP/HTTPS links
- **Mention removal**: Removing @username mentions
- **Hashtag handling**: Removing # symbols (BiLSTM) or keeping words (DistilBERT)
- **Non-ASCII removal**: Removing emojis and special characters
- **Text normalization**: Lowercasing, collapsing repeated characters
- **Tokenization**: Word-level for BiLSTM, subword-level for DistilBERT

### BiLSTM Model

- **Architecture**: Bidirectional LSTM with attention mechanism
- **Embeddings**: Pre-trained GloVe Twitter embeddings (200 dimensions)
- **Vocabulary**: Built from training data with minimum frequency threshold
- **Sequence length**: Maximum 48 tokens
- **Hyperparameters**: Dropout (0.4), learning rate (1e-3), weight decay (1e-4)

### DistilBERT Model

- **Base model**: `distilbert-base-uncased` from Hugging Face
- **Fine-tuning**: Full fine-tuning on Sentiment140 dataset
- **Sequence length**: 64 tokens (configurable)
- **Training**: AdamW optimizer with learning rate scheduling
- **Regularization**: Early stopping based on validation loss

## 📊 Model Comparison

The DistilBERT model outperforms the BiLSTM baseline across all metrics:

- **Accuracy**: +8.11% improvement
- **F1 Score**: +8.11% improvement
- **ROC-AUC**: 0.9652 (excellent discrimination)

However, DistilBERT requires significantly more parameters (66M vs 0.5M) and longer training time.

## 📁 Generated Files

The training scripts generate the following outputs (excluded from repository):

- `models/`: Trained model checkpoints
- `artifacts/`: Preprocessed data, vocabulary, predictions, metrics
- `plots/`: Visualization plots (learning curves, confusion matrices, etc.)
- `reports/`: Classification reports and model comparison tables
- `logs/`: Training logs
- `cache/`: Cached datasets and tokenized sequences

## 🛠️ Tools

Additional utility scripts in the `tools/` directory:

- `bert_progress_probe.py`: Monitor DistilBERT training progress
- `fix_splits_and_reeval.py`: Fix data splits and re-evaluate models
- `progress_audit.py`: Audit training progress

## 📝 Notes

- All experiments use a fixed random seed (42) for reproducibility
- The project supports both CPU and GPU training (with automatic device detection)
- MPS (Metal Performance Shaders) support for Apple Silicon Macs
- Model checkpoints and generated artifacts are excluded from the repository due to size

## 🤝 Contributing

This is a course assignment project. Feel free to fork and modify for your own use!

## 📄 License

This project is for educational purposes as part of the Deep Learning module assignment.

## 👤 Author

Developed as part of the Deep Learning module coursework.

---

**Note**: This project was developed for academic purposes as part of my Deep Learning module assignment at APU (Asia Pacific University).

