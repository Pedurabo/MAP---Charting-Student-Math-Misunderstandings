#!/usr/bin/env python3
"""
Simple Prediction Script for MAP Competition

This script loads the trained model and generates predictions for the test set.
"""

import os
import sys
import torch
import pandas as pd
from pathlib import Path
import logging
from typing import List, Dict

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data import load_data, MAPDataset
from src.models import MAPModel
from src.evaluation import create_submission_file
from src.config.config import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_predictions(
    model_path: str = "simple_models/simple_model.pt",
    test_data_path: str = "data/test.csv",
    output_path: str = "simple_submission.csv"
):
    """Generate predictions and create submission file."""
    print("🔮 Starting Prediction Generation...")
    
    # Configuration
    device = "cpu"
    max_length = 256
    batch_size = 4
    
    print(f"📊 Loading test data...")
    # Load test data
    test_data = pd.read_csv(test_data_path)
    print(f"  Test samples: {len(test_data)}")
    
    print(f"🤖 Loading trained model...")
    # Load model
    try:
        model = MAPModel.load_model(model_path, device=device)
        model.eval()
        print(f"  ✅ Model loaded successfully")
    except Exception as e:
        print(f"  ❌ Failed to load model: {e}")
        return None
    
    print(f"🔧 Creating tokenizer...")
    # Create tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"📦 Creating test dataset...")
    # Create test dataset
    label_mapping = config.get_label_mapping()
    test_dataset = MAPDataset(
        data=test_data,
        tokenizer=tokenizer,
        is_training=False,  # Inference mode
        max_length=max_length,
        label_mapping=label_mapping
    )
    
    # Create DataLoader
    from torch.utils.data import DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0  # Disable multiprocessing for Windows
    )
    
    print(f"🎯 Generating predictions...")
    all_predictions = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Get probabilities
            probs = torch.sigmoid(outputs.combined_logits)
            
            # Get top-3 predictions for each sample
            batch_size = probs.size(0)
            for i in range(batch_size):
                sample_probs = probs[i]
                
                # Get top-3 indices
                top_indices = torch.argsort(sample_probs, descending=True)[:3]
                
                # Convert to label names
                predictions = []
                for idx in top_indices:
                    label_id = idx.item()
                    # Map back to category:misconception format
                    category_idx = label_id // len(label_mapping['misconceptions'])
                    misconception_idx = label_id % len(label_mapping['misconceptions'])
                    
                    if category_idx < len(label_mapping['categories']) and misconception_idx < len(label_mapping['misconceptions']):
                        category = label_mapping['categories'][category_idx]
                        misconception = label_mapping['misconceptions'][misconception_idx]
                        pred_label = f"{category}:{misconception}"
                        predictions.append(pred_label)
                
                # Ensure we have at least one prediction
                if not predictions:
                    predictions = ["True_Correct:NA"]
                
                # Pad to 3 predictions if needed
                while len(predictions) < 3:
                    predictions.append(predictions[0])  # Repeat first prediction
                
                all_predictions.append(predictions[:3])  # Take only top 3
    
    print(f"  ✅ Generated {len(all_predictions)} predictions")
    
    print(f"📄 Creating submission file...")
    # Create submission DataFrame
    submission_data = []
    for i, predictions in enumerate(all_predictions):
        row_id = test_data.iloc[i]['row_id']
        pred_string = " ".join(predictions)
        submission_data.append({
            'row_id': row_id,
            'Category:Misconception': pred_string
        })
    
    submission_df = pd.DataFrame(submission_data)
    
    # Save submission file
    submission_df.to_csv(output_path, index=False)
    print(f"  ✅ Submission saved to: {output_path}")
    
    # Display sample predictions
    print(f"\n📋 Sample Predictions:")
    for i in range(min(5, len(submission_df))):
        row = submission_df.iloc[i]
        print(f"  Row {row['row_id']}: {row['Category:Misconception']}")
    
    print(f"\n🎉 Prediction generation completed successfully!")
    return output_path

def main():
    """Main function."""
    try:
        # Check if model exists
        model_path = "simple_models/simple_model.pt"
        if not Path(model_path).exists():
            print(f"❌ Model not found at {model_path}")
            print(f"   Please run simple_train.py first to train the model.")
            return
        
        # Generate predictions
        submission_path = generate_predictions()
        
        if submission_path:
            print(f"\n📋 Summary:")
            print(f"  ✅ Predictions generated successfully")
            print(f"  ✅ Submission file: {submission_path}")
            print(f"\n📚 Next steps:")
            print(f"  1. Review the submission file")
            print(f"  2. Submit to Kaggle competition")
            print(f"  3. Check leaderboard score")
        
    except Exception as e:
        print(f"❌ Prediction generation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
