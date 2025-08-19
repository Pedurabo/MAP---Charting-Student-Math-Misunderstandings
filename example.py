#!/usr/bin/env python3
"""
MAP Competition Example Script

This script demonstrates how to use the MAP competition solution
with sample data and basic functionality.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def create_sample_data():
    """Create sample data for demonstration."""
    print("📝 Creating sample data...")
    
    # Sample training data
    train_data = pd.DataFrame({
        'row_id': range(100),
        'QuestionId': [f'Q{i:03d}' for i in range(100)],
        'QuestionText': [
            'What is 2 + 3?' for _ in range(25)
        ] + [
            'What is 5 * 4?' for _ in range(25)
        ] + [
            'What is 10 / 2?' for _ in range(25)
        ] + [
            'What is 7 - 3?' for _ in range(25)
        ],
        'MC_Answer': [
            'A' for _ in range(25)
        ] + [
            'B' for _ in range(25)
        ] + [
            'C' for _ in range(25)
        ] + [
            'D' for _ in range(25)
        ],
        'StudentExplanation': [
            'I added 2 and 3 to get 5' for _ in range(25)
        ] + [
            'I multiplied 5 by 4 to get 20' for _ in range(25)
        ] + [
            'I divided 10 by 2 to get 5' for _ in range(25)
        ] + [
            'I subtracted 3 from 7 to get 4' for _ in range(25)
        ],
        'Category': [
            'True_Correct' for _ in range(20)
        ] + [
            'True_Misconception' for _ in range(5)
        ] + [
            'False_Correct' for _ in range(20)
        ] + [
            'False_Misconception' for _ in range(5)
        ] + [
            'True_Neither' for _ in range(20)
        ] + [
            'False_Neither' for _ in range(30)
        ],
        'Misconception': [
            'NA' for _ in range(40)
        ] + [
            'Incomplete' for _ in range(20)
        ] + [
            'Overgeneralization' for _ in range(20)
        ] + [
            'Procedural' for _ in range(10)
        ] + [
            'Conceptual' for _ in range(10)
        ]
    })
    
    # Sample test data
    test_data = pd.DataFrame({
        'row_id': range(100, 120),
        'QuestionId': [f'Q{i:03d}' for i in range(100, 120)],
        'QuestionText': [
            'What is 3 + 4?' for _ in range(20)
        ],
        'MC_Answer': [
            'A' for _ in range(20)
        ],
        'StudentExplanation': [
            'I added 3 and 4 to get 7' for _ in range(20)
        ]
    })
    
    # Create data directory
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    
    # Save sample data
    train_data.to_csv(data_dir / 'train.csv', index=False)
    test_data.to_csv(data_dir / 'test.csv', index=False)
    
    print(f"✅ Sample data created:")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Test samples: {len(test_data)}")
    print(f"  Saved to: {data_dir}")
    
    return train_data, test_data

def demonstrate_data_analysis():
    """Demonstrate data analysis functionality."""
    print("\n🔍 Demonstrating Data Analysis...")
    
    from src.data import load_data, analyze_data, save_analysis
    
    # Load data
    train_data, test_data = load_data('data/train.csv', 'data/test.csv')
    
    # Analyze data
    train_analysis = analyze_data(train_data, "train")
    test_analysis = analyze_data(test_data, "test")
    
    # Print analysis summary
    print(f"📊 Analysis Summary:")
    print(f"  Training samples: {train_analysis['total_samples']}")
    print(f"  Test samples: {test_analysis['total_samples']}")
    
    if 'category_distribution' in train_analysis:
        print(f"  Categories: {train_analysis['category_distribution']}")
    
    if 'misconception_distribution' in train_analysis:
        print(f"  Misconceptions: {train_analysis['misconception_distribution']}")
    
    return train_data, test_data

def demonstrate_model_creation():
    """Demonstrate model creation functionality."""
    print("\n🤖 Demonstrating Model Creation...")
    
    from src.models import create_model
    from src.config.config import config
    
    # Create model
    model = create_model(
        model_name="microsoft/DialoGPT-medium",
        num_categories=len(config.get_label_mapping()['categories']),
        num_misconceptions=len(config.get_label_mapping()['misconceptions']),
        device="cpu"  # Use CPU for demo
    )
    
    print(f"✅ Model created successfully:")
    print(f"  Model type: {type(model).__name__}")
    print(f"  Base model: {model.model_name}")
    print(f"  Categories: {model.num_categories}")
    print(f"  Misconceptions: {model.num_misconceptions}")
    
    return model

def demonstrate_prediction():
    """Demonstrate prediction functionality."""
    print("\n🔮 Demonstrating Prediction...")
    
    from src.evaluation import create_submission_file
    
    # Create sample predictions
    sample_predictions = [
        ['True_Correct:NA', 'False_Correct:NA', 'True_Misconception:Incomplete'],
        ['False_Misconception:Incomplete', 'True_Correct:NA', 'False_Neither:NA'],
        ['True_Misconception:Conceptual', 'True_Correct:NA', 'False_Misconception:Procedural']
    ]
    
    sample_row_ids = [100, 101, 102]
    
    # Create submission file
    submission_df = create_submission_file(
        sample_predictions, 
        sample_row_ids, 
        'example_submission.csv'
    )
    
    print(f"✅ Sample predictions created:")
    print(f"  Predictions: {len(submission_df)}")
    print(f"  Sample prediction: {submission_df.iloc[0]['Category:Misconception']}")
    
    return submission_df

def demonstrate_evaluation():
    """Demonstrate evaluation functionality."""
    print("\n📈 Demonstrating Evaluation...")
    
    from src.evaluation import map_at_k, print_evaluation_summary
    
    # Sample true labels and predictions
    y_true = [
        ['True_Correct:NA'],
        ['False_Misconception:Incomplete'],
        ['True_Misconception:Conceptual']
    ]
    
    y_pred = [
        ['True_Correct:NA', 'False_Correct:NA', 'True_Misconception:Incomplete'],
        ['False_Misconception:Incomplete', 'True_Correct:NA', 'False_Neither:NA'],
        ['True_Misconception:Conceptual', 'True_Correct:NA', 'False_Misconception:Procedural']
    ]
    
    # Calculate MAP@3
    map_score = map_at_k(y_true, y_pred, k=3)
    
    print(f"✅ Evaluation completed:")
    print(f"  MAP@3 Score: {map_score:.4f}")
    
    return map_score

def demonstrate_full_pipeline():
    """Demonstrate the full pipeline."""
    print("\n🎯 Demonstrating Full Pipeline...")
    
    # Step 1: Create sample data
    train_data, test_data = create_sample_data()
    
    # Step 2: Data analysis
    train_data, test_data = demonstrate_data_analysis()
    
    # Step 3: Model creation
    model = demonstrate_model_creation()
    
    # Step 4: Prediction
    submission_df = demonstrate_prediction()
    
    # Step 5: Evaluation
    map_score = demonstrate_evaluation()
    
    print(f"\n🎉 Full pipeline demonstration completed!")
    print(f"  Sample data: ✓")
    print(f"  Data analysis: ✓")
    print(f"  Model creation: ✓")
    print(f"  Prediction: ✓")
    print(f"  Evaluation: ✓")
    print(f"  MAP@3 Score: {map_score:.4f}")

def main():
    """Main demonstration function."""
    print("🎯 MAP Competition Solution Demonstration")
    print("=" * 50)
    
    try:
        # Run full pipeline demonstration
        demonstrate_full_pipeline()
        
        print("\n📚 Next Steps:")
        print("1. Download real competition data from Kaggle")
        print("2. Run: python main.py --analyze-only --train data/train.csv --test data/test.csv")
        print("3. Run: python main.py --train data/train.csv --test data/test.csv")
        print("4. Submit results to Kaggle leaderboard")
        
    except Exception as e:
        print(f"❌ Error during demonstration: {e}")
        print("Please check your installation and dependencies.")

if __name__ == "__main__":
    main()
