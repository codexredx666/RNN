# RNN Resume Classification Project

An end-to-end Recurrent Neural Network (RNN) project for classifying resumes into different job categories. This project uses LSTM/GRU with attention mechanism for text classification.

## Features

- **RNN-based Classification**: Supports LSTM, GRU, and vanilla RNN
- **Attention Mechanism**: Self-attention for better feature extraction
- **Bidirectional RNN**: Captures context from both directions
- **Early Stopping**: Prevents overfitting with patience-based stopping
- **TensorBoard Logging**: Track training progress
- **Comprehensive Evaluation**: Metrics, confusion matrix, classification report

## Project Structure

```
RNN/
├── config.yaml              # Configuration file
├── requirements.txt         # Python dependencies
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
├── inference.py             # Inference script
├── README.md                # This file
├── .gitignore              # Git ignore rules
├── data/
│   ├── raw/                 # Raw data directory
│   ├── processed/           # Processed data
│   └── vocab.pkl            # Vocabulary file
├── models/
│   └── *.pt                 # Saved model checkpoints
├── results/                 # Evaluation results
├── logs/                    # TensorBoard logs
└── src/
    ├── data/
    │   ├── preprocessing.py  # Text preprocessing
    │   └── dataset.py        # Dataset classes
    ├── models/
    │   ├── rnn_classifier.py # RNN classifier model
    │   └── attention.py      # Attention mechanisms
    ├── training/
    │   ├── trainer.py        # Training loop
    │   └── utils.py          # Training utilities
    ├── evaluation/
    │   └── evaluator.py      # Evaluation metrics
    └── inference/
        └── __init__.py       # Inference class
```

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

This project is designed to work with the [Resume Dataset from Kaggle](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset).

### Expected Data Format

**Option 1: Directory structure**
```
data/raw/
├── Category1/
│   ├── resume1.txt
│   ├── resume2.txt
│   └── ...
├── Category2/
│   ├── resume1.txt
│   └── ...
└── ...
```

**Option 2: CSV file**
A CSV file with columns for resume text and category labels.

## Usage

### Training

Train the model with default configuration:
```bash
python train.py --config config.yaml
```

Train with custom parameters:
```bash
python train.py \
    --config config.yaml \
    --data_dir data/raw \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.002
```

Resume training from a checkpoint:
```bash
python train.py --config config.yaml --resume models/best_model.pt
```

### Evaluation

Evaluate the trained model:
```bash
python evaluate.py \
    --config config.yaml \
    --checkpoint models/best_model.pt \
    --data_dir data/raw
```

### Inference

Predict category for a single resume:
```bash
python inference.py \
    --config config.yaml \
    --checkpoint models/best_model.pt \
    --text "Experienced software engineer with Python and Java skills..."
```

Predict from a file:
```bash
python inference.py \
    --config config.yaml \
    --checkpoint models/best_model.pt \
    --file resume.txt
```

Batch prediction from a file (one resume per line):
```bash
python inference.py \
    --config config.yaml \
    --checkpoint models/best_model.pt \
    --batch_file resumes.txt
```

## Configuration

Edit `config.yaml` to customize:

```yaml
# Data Configuration
data:
  data_dir: "data/raw"
  train_ratio: 0.7
  val_ratio: 0.15
  test_ratio: 0.15
  max_seq_len: 500
  min_freq: 2

# Model Configuration
model:
  rnn_type: "lstm"      # lstm, gru, rnn
  embed_dim: 128
  hidden_dim: 256
  num_layers: 2
  dropout: 0.3
  bidirectional: true
  use_attention: true

# Training Configuration
training:
  num_epochs: 20
  batch_size: 32
  learning_rate: 0.001
  early_stopping_patience: 5
```

## Model Architecture

```
Input (Sequence of tokens)
    ↓
Embedding Layer (vocab_size → embed_dim)
    ↓
Bidirectional RNN (LSTM/GRU)
    ↓
Self-Attention
    ↓
Global Average Pooling
    ↓
Classifier (Linear → ReLU → Dropout → Linear)
    ↓
Output (Class probabilities)
```

## Results

After training and evaluation, the following files are generated in `results/`:
- `metrics.json` - Evaluation metrics
- `classification_report.txt` - Detailed classification report
- `confusion_matrix.png` - Confusion matrix visualization
- `per_class_metrics.png` - Per-class performance visualization

## Dependencies

- PyTorch >= 1.9.0
- torchtext >= 0.10.0
- numpy >= 1.19.0
- pandas >= 1.3.0
- scikit-learn >= 0.24.0
- nltk >= 3.6.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- tqdm >= 4.60.0
- pyyaml >= 5.4.0

## Kaggle Dataset

To use the Kaggle resume dataset:

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
2. Extract the files to `data/raw/`
3. Run training

Or use the Kaggle API:
```bash
kaggle datasets download -d snehaanbhawal/resume-dataset
unzip resume-dataset.zip -d data/raw/
```

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request
