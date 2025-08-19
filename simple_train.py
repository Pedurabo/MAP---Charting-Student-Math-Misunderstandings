#!/usr/bin/env python3
"""
Simple Training Script for MAP Competition

This script provides a simplified training approach that bypasses 
the complex configuration system and focuses on getting the model trained.
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data import load_data, create_dataloaders
from src.models import create_model
from src.evaluation import map_at_k
from src.config.config import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def simple_train():
    """Simple training function."""
    print("🚀 Starting Simple MAP Competition Training...")
    
    # Configuration
    device = "cpu"  # Use CPU for now
    batch_size = 4  # Small batch size for CPU
    learning_rate = 2e-5
    num_epochs = 1
    max_length = 256  # Shorter sequences for faster training
    
    # Create output directory
    output_dir = Path("simple_models")
    output_dir.mkdir(exist_ok=True)
    
    print(f"📊 Loading data...")
    # Load data (use smaller sample for testing)
    train_data, test_data = load_data("data/train.csv", "data/test.csv", sample_size=1000)
    print(f"  Training samples: {len(train_data)}")
    print(f"  Test samples: {len(test_data)}")
    
    print(f"🤖 Creating model...")
    # Create model
    label_mapping = config.get_label_mapping()
    num_categories = len(label_mapping['categories'])
    num_misconceptions = len(label_mapping['misconceptions'])
    
    model = create_model(
        model_name="microsoft/DialoGPT-medium",
        num_categories=num_categories,
        num_misconceptions=num_misconceptions,
        device=device,
        max_length=max_length
    )
    
    print(f"📦 Creating dataloaders...")
    # Create tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create dataloaders (disable multiprocessing for Windows)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data=train_data,
        test_data=test_data,
        tokenizer=tokenizer,
        batch_size=batch_size,
        val_split=0.2,
        max_length=max_length
    )
    
    # Disable multiprocessing for Windows compatibility
    train_loader.num_workers = 0
    val_loader.num_workers = 0
    test_loader.num_workers = 0
    
    print(f"⚙️ Setting up training...")
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Loss function
    criterion = nn.BCEWithLogitsLoss()
    
    print(f"🎯 Starting training for {num_epochs} epochs...")
    
    # Training loop
    model.train()
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        epoch_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            
            loss = outputs.loss
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
            
            # Break early for testing (remove this for full training)
            if batch_idx >= 10:  # Only train on first 10 batches for testing
                break
        
        avg_loss = epoch_loss / num_batches
        print(f"Epoch {epoch + 1} - Average Loss: {avg_loss:.4f}")
    
    print(f"💾 Saving model...")
    # Save model
    model_path = output_dir / "simple_model.pt"
    model.save_model(str(model_path))
    
    print(f"✅ Training completed!")
    print(f"  Model saved to: {model_path}")
    print(f"  Training batches processed: {num_batches}")
    
    # Quick validation
    print(f"🔍 Running quick validation...")
    model.eval()
    
    val_loss = 0
    val_batches = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            val_loss += outputs.loss.item()
            val_batches += 1
            
            # Only validate on a few batches for testing
            if batch_idx >= 5:
                break
    
    avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
    print(f"Validation Loss: {avg_val_loss:.4f}")
    
    print(f"🎉 Simple training completed successfully!")
    return model_path

def main():
    """Main function."""
    try:
        model_path = simple_train()
        print(f"\n📋 Summary:")
        print(f"  ✅ Model trained and saved to: {model_path}")
        print(f"  ✅ Ready for prediction generation")
        print(f"\n📚 Next steps:")
        print(f"  1. Generate predictions: python -c \"from simple_train import *; generate_predictions()\"")
        print(f"  2. Create submission file")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
