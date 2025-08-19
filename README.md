# MAP - Charting Student Math Misunderstandings

## Project Overview

This project addresses the MAP (Misconception Annotation Project) competition on Kaggle, which challenges participants to develop an NLP model that predicts students' potential math misconceptions based on their open-ended responses.

### Problem Statement
- **Input**: Student explanations in open-ended responses
- **Output**: Predictions of potential math misconceptions (Category:Misconception pairs)
- **Evaluation**: Mean Average Precision @ 3 (MAP@3)
- **Submission Format**: Up to 3 Category:Misconception predictions per response, space-delimited

### Key Features
- Multi-label classification with ranking
- Educational domain-specific NLP
- Mathematical content understanding
- Misconception detection and categorization

## Project Structure

```
MAP---Charting-Student-Math-Misunderstandings/
├── data/                   # Data files (train, test, sample submission)
├── src/                    # Source code
│   ├── data/              # Data processing and loading
│   ├── models/            # Model implementations
│   ├── utils/             # Utility functions
│   └── config/            # Configuration files
├── notebooks/             # Jupyter notebooks for exploration and submission
├── models/                # Saved model files
├── results/               # Results and predictions
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Data**:
   - Place competition data files in the `data/` directory
   - Required files: `train.csv`, `test.csv`, `sample_submission.csv`

3. **Run Exploration**:
   ```bash
   jupyter notebook notebooks/01_data_exploration.ipynb
   ```

4. **Train Model**:
   ```bash
   python src/train.py
   ```

5. **Generate Predictions**:
   ```bash
   python src/predict.py
   ```

## Model Approach

### Baseline Strategy
1. **Text Preprocessing**: Clean and normalize student responses
2. **Feature Engineering**: Extract mathematical content and linguistic features
3. **Model Architecture**: Transformer-based models (BERT, RoBERTa) with custom heads
4. **Multi-label Classification**: Predict Category:Misconception pairs with ranking
5. **Ensemble Methods**: Combine multiple models for better performance

### Advanced Techniques
- Domain-specific pre-training on mathematical text
- Curriculum learning for misconception detection
- Attention mechanisms for mathematical reasoning
- Cross-validation strategies for robust evaluation

## Evaluation Metric

**MAP@3 (Mean Average Precision @ 3)**:
- Evaluates the precision of top-3 predictions
- Accounts for ranking order of predictions
- Only one correct label per observation
- Higher scores for correct predictions in higher ranks

## Submission Format

```csv
row_id,Category:Misconception
36696,True_Correct:NA False_Neither:NA False_Misconception:Incomplete
36697,True_Correct:NA False_Neither:NA False_Misconception:Incomplete
```

## Timeline

- **Start Date**: July 10, 2025
- **Entry Deadline**: October 8, 2025
- **Final Submission**: October 15, 2025

## Resources

- [Competition Page](https://kaggle.com/competitions/map-charting-student-math-misunderstandings)
- [Evaluation Metric Details](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Mean_average_precision)
- [Educational NLP Resources](https://github.com/edunlp/awesome-educational-nlp)

## Team

This project is developed for the MAP competition hosted by Vanderbilt University and The Learning Agency, supported by the Gates Foundation and Walton Family Foundation.
