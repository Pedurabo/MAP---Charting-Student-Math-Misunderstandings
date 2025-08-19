# MAP Competition Quick Start Guide

## 🚀 Getting Started

This guide will help you quickly get up and running with the MAP (Charting Student Math Misunderstandings) competition solution.

## 📋 Prerequisites

1. **Python 3.8+** installed
2. **Git** for cloning the repository
3. **Competition data** downloaded from Kaggle

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd MAP---Charting-Student-Math-Misunderstandings
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Competition Data
```bash
# Download from Kaggle (requires kaggle CLI)
kaggle competitions download -c map-charting-student-math-misunderstandings

# Or manually download and place in data/ directory:
# - train.csv
# - test.csv
# - sample_submission.csv
```

## 🎯 Quick Start Commands

### 1. Data Analysis Only
```bash
python main.py --analyze-only --train data/train.csv --test data/test.csv
```

### 2. Full Pipeline (Training + Prediction)
```bash
python main.py --train data/train.csv --test data/test.csv --output-dir results
```

### 3. Prediction Only (Using Pre-trained Model)
```bash
python main.py --predict-only --model models/best_model.pt --test data/test.csv
```

### 4. Skip Training (Use Existing Model)
```bash
python main.py --train data/train.csv --test data/test.csv --skip-training
```

## 📊 Expected Output Structure

After running the pipeline, you'll have:

```
results/
├── train_analysis.json          # Training data analysis
├── test_analysis.json           # Test data analysis
├── submission.csv               # Competition submission file
├── predictions.json             # Raw predictions
├── prediction_analysis.json     # Prediction analysis
└── models/                      # Trained models
    ├── best_model.pt
    ├── final_model.pt
    └── training.log
```

## 🔧 Configuration

### Training Configuration
Edit `configs/training.yaml` to customize:
- Model architecture
- Training hyperparameters
- Data preprocessing
- Evaluation settings

### Key Configuration Options
```yaml
model:
  name: "microsoft/DialoGPT-medium"  # Base model
  max_length: 512                    # Sequence length
  dropout: 0.1                       # Dropout rate

training:
  batch_size: 8                      # Batch size
  learning_rate: 2e-5                # Learning rate
  num_epochs: 10                     # Training epochs
  weight_decay: 0.01                 # Weight decay

evaluation:
  metric: "map_at_3"                 # Evaluation metric
  top_k: 3                           # Top-k predictions
```

## 🏗️ Team Structure

The solution is organized into 8 core teams:

1. **Data Engineering Team** - Data loading, preprocessing, math content processing
2. **Model Architecture Team** - Base models, classification heads, attention mechanisms
3. **Training & Optimization Team** - Training pipeline, hyperparameter optimization
4. **Evaluation & Metrics Team** - MAP@3 implementation, validation
5. **Feature Engineering Team** - Text features, math features, domain features
6. **Ensemble & Post-processing Team** - Ensemble methods, post-processing
7. **Infrastructure & DevOps Team** - Training infrastructure, CI/CD pipeline
8. **Quality Assurance Team** - Testing framework, validation

## 📈 Competition Task

The MAP competition requires predicting math misconceptions in three steps:

1. **Determine if selected answer is correct** (True/False)
2. **Assess if explanation contains misconception** (Correct/Misconception/Neither)
3. **Identify specific misconception type** (NA, Incomplete, Overgeneralization, etc.)

### Submission Format
```
row_id,Category:Misconception
36696,True_Correct:NA False_Neither:NA False_Misconception:Incomplete
36697,True_Correct:NA False_Neither:NA False_Misconception:Incomplete
```

### Evaluation Metric
- **MAP@3** (Mean Average Precision at 3)
- Up to 3 predictions per sample
- Space-separated predictions

## 🔍 Data Analysis

Run data analysis to understand the competition:

```bash
python main.py --analyze-only --train data/train.csv --test data/test.csv
```

This will generate:
- Data statistics and distributions
- Category and misconception analysis
- Text length analysis
- Missing value analysis

## 🚀 Training

Start training with default configuration:

```bash
python main.py --train data/train.csv --test data/test.csv
```

### Training Features
- **Early stopping** based on validation MAP@3
- **Checkpointing** with best model saving
- **WandB integration** for experiment tracking
- **Gradient clipping** and learning rate scheduling
- **Multi-GPU support** for distributed training

## 🔮 Prediction

Generate predictions for submission:

```bash
python main.py --predict-only --model models/best_model.pt --test data/test.csv
```

### Prediction Features
- **Batch processing** for efficiency
- **Confidence scoring** for predictions
- **Submission validation** to ensure correct format
- **Prediction analysis** for insights

## 📊 Evaluation

The solution includes comprehensive evaluation:

- **MAP@3 metric** implementation
- **Cross-validation** framework
- **Model interpretability** tools
- **Error analysis** capabilities

## 🛠️ Advanced Usage

### Custom Model Architecture
```python
from src.models import create_model

# Create custom model
model = create_model(
    model_name="microsoft/DialoGPT-large",
    num_categories=6,
    num_misconceptions=6,
    dropout=0.2
)
```

### Custom Training Configuration
```yaml
# configs/custom_training.yaml
model:
  name: "microsoft/DialoGPT-large"
  max_length: 1024
  dropout: 0.2

training:
  batch_size: 4
  learning_rate: 1e-5
  num_epochs: 20
```

### Ensemble Methods
```python
from src.models import MAPEnsembleModel

# Create ensemble
ensemble = MAPEnsembleModel([model1, model2, model3], weights=[0.4, 0.3, 0.3])
```

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in config
   - Use gradient accumulation
   - Enable mixed precision training

2. **Data Loading Errors**
   - Check file paths
   - Verify CSV format
   - Ensure required columns exist

3. **Model Training Issues**
   - Check learning rate
   - Verify data preprocessing
   - Monitor loss curves

### Debug Mode
```bash
python main.py --train data/train.csv --test data/test.csv --log-level DEBUG
```

## 📚 Additional Resources

- **Team Allocation Strategy**: `docs/team-breakdown.md`
- **Implementation Guide**: `docs/implementation-guide.md`
- **Pipeline Architecture**: `docs/pipeline-architecture.md`
- **Configuration Reference**: `configs/training.yaml`

## 🎯 Next Steps

1. **Download competition data**
2. **Run data analysis** to understand the dataset
3. **Start training** with default configuration
4. **Experiment** with different models and hyperparameters
5. **Generate predictions** and create submission
6. **Submit** to Kaggle leaderboard

## 🤝 Contributing

This solution is designed for team collaboration. Each team has specific responsibilities and deliverables. See `docs/team-breakdown.md` for detailed team structure and tasks.

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the documentation
3. Check the logs for error messages
4. Verify your data and configuration

---

**Good luck with the MAP competition! 🎉**
