#!/usr/bin/env python3
"""
MAP Competition Main Script

This script provides a unified interface for the MAP competition solution,
including training, prediction, evaluation, and analysis capabilities.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data import load_data, analyze_data, save_analysis
from src.models import MAPModel, create_model
from src.evaluation import (
    map_at_k, 
    evaluate_model_predictions, 
    print_evaluation_summary,
    create_submission_file
)
from src.config.config import config

def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration."""
    log_level = getattr(logging, level.upper())
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )

def analyze_competition_data(train_path: str, test_path: str, output_dir: str = "results"):
    """Analyze competition data and generate insights."""
    print("🔍 Analyzing MAP Competition Data...")
    
    # Load data
    train_data, test_data = load_data(train_path, test_path)
    
    # Analyze data
    train_analysis = analyze_data(train_data, "train")
    test_analysis = analyze_data(test_data, "test")
    
    # Save analysis
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    save_analysis(train_analysis, output_path / "train_analysis.json")
    save_analysis(test_analysis, output_path / "test_analysis.json")
    
    # Print summary
    print(f"\n📊 Data Analysis Summary:")
    print(f"  Training samples: {train_analysis['total_samples']}")
    print(f"  Test samples: {test_analysis['total_samples']}")
    
    if 'category_distribution' in train_analysis:
        print(f"  Categories: {len(train_analysis['category_distribution'])}")
    if 'misconception_distribution' in train_analysis:
        print(f"  Misconceptions: {len(train_analysis['misconception_distribution'])}")
    
    print(f"  Analysis saved to: {output_path}")
    
    return train_data, test_data

def train_model(train_data, test_data, config_path: str = "configs/training.yaml", 
                output_dir: str = "models"):
    """Train the MAP competition model."""
    print("🚀 Training MAP Competition Model...")
    
    # Import here to avoid circular imports
    from src.models.train import MAPTrainer
    
    # Create trainer
    trainer = MAPTrainer(config_path=config_path)
    
    # Override output directory
    if output_dir:
        trainer.output_dir = Path(output_dir)
        trainer.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Start training
    trainer.train()
    
    print(f"✅ Training completed! Model saved to: {trainer.output_dir}")
    return trainer.output_dir

def generate_predictions(model_path: str, test_data_path: str, output_dir: str = "results"):
    """Generate predictions for the test set."""
    print("🔮 Generating Predictions...")
    
    # Import here to avoid circular imports
    from src.models.predict import MAPPredictor
    
    # Create predictor
    predictor = MAPPredictor(model_path)
    
    # Load test data
    import pandas as pd
    test_data = pd.read_csv(test_data_path)
    
    # Generate predictions
    predictions = predictor.predict_batch(test_data)
    
    # Save predictions
    output_path = predictor.save_predictions(predictions, test_data, output_dir)
    
    print(f"✅ Predictions generated! Results saved to: {output_path}")
    return predictions

def evaluate_predictions(predictions, true_labels, row_ids, output_dir: str = "results"):
    """Evaluate model predictions."""
    print("📈 Evaluating Model Performance...")
    
    # Evaluate predictions
    results = evaluate_model_predictions(
        predictions, 
        true_labels, 
        row_ids, 
        save_analysis=True, 
        output_dir=output_dir
    )
    
    # Print summary
    print_evaluation_summary(results)
    
    return results

def create_competition_submission(predictions, row_ids, output_path: str = "submission.csv"):
    """Create competition submission file."""
    print("📝 Creating Competition Submission...")
    
    # Create submission file
    submission_df = create_submission_file(predictions, row_ids, output_path)
    
    print(f"✅ Submission file created: {output_path}")
    print(f"  Total predictions: {len(submission_df)}")
    
    return submission_df

def run_full_pipeline(train_path: str, test_path: str, config_path: str = "configs/training.yaml",
                     output_dir: str = "results", skip_training: bool = False):
    """Run the complete MAP competition pipeline."""
    print("🎯 MAP Competition Full Pipeline")
    print("=" * 50)
    
    # Step 1: Data Analysis
    train_data, test_data = analyze_competition_data(train_path, test_path, output_dir)
    
    # Step 2: Model Training (optional)
    model_dir = None
    if not skip_training:
        model_dir = train_model(train_data, test_data, config_path, f"{output_dir}/models")
    else:
        print("⏭️  Skipping training (use --skip-training to enable)")
    
    # Step 3: Generate Predictions
    if model_dir:
        model_path = model_dir / "best_model.pt"
        if model_path.exists():
            predictions = generate_predictions(str(model_path), test_path, output_dir)
        else:
            print("⚠️  No trained model found. Skipping predictions.")
            return
    else:
        print("⚠️  No model directory. Skipping predictions.")
        return
    
    # Step 4: Create Submission
    row_ids = test_data['row_id'].tolist()
    submission_path = f"{output_dir}/submission.csv"
    create_competition_submission(predictions, row_ids, submission_path)
    
    print("\n🎉 Pipeline completed successfully!")
    print(f"📁 All results saved to: {output_dir}")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="MAP Competition - Charting Student Math Misunderstandings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python main.py --train data/train.csv --test data/test.csv
  
  # Analyze data only
  python main.py --analyze-only --train data/train.csv --test data/test.csv
  
  # Generate predictions from existing model
  python main.py --predict-only --model models/best_model.pt --test data/test.csv
  
  # Skip training (use existing model)
  python main.py --train data/train.csv --test data/test.csv --skip-training
        """
    )
    
    # Data arguments
    parser.add_argument('--train', type=str, required=True, help='Path to training data')
    parser.add_argument('--test', type=str, required=True, help='Path to test data')
    
    # Pipeline control
    parser.add_argument('--analyze-only', action='store_true', help='Only analyze data')
    parser.add_argument('--predict-only', action='store_true', help='Only generate predictions')
    parser.add_argument('--skip-training', action='store_true', help='Skip model training')
    
    # Model arguments
    parser.add_argument('--model', type=str, help='Path to trained model (for predict-only)')
    parser.add_argument('--config', type=str, default='configs/training.yaml', help='Training config')
    
    # Output arguments
    parser.add_argument('--output-dir', type=str, default='results', help='Output directory')
    parser.add_argument('--log-level', type=str, default='INFO', help='Logging level')
    parser.add_argument('--log-file', type=str, help='Log file path')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, args.log_file)
    
    # Validate arguments
    if args.predict_only and not args.model:
        parser.error("--model is required when using --predict-only")
    
    if not os.path.exists(args.train):
        parser.error(f"Training data file not found: {args.train}")
    
    if not os.path.exists(args.test):
        parser.error(f"Test data file not found: {args.test}")
    
    # Run appropriate pipeline
    if args.analyze_only:
        print("🔍 Data Analysis Mode")
        analyze_competition_data(args.train, args.test, args.output_dir)
    
    elif args.predict_only:
        print("🔮 Prediction Mode")
        generate_predictions(args.model, args.test, args.output_dir)
    
    else:
        print("🎯 Full Pipeline Mode")
        run_full_pipeline(
            args.train, 
            args.test, 
            args.config, 
            args.output_dir, 
            args.skip_training
        )

if __name__ == "__main__":
    main()
