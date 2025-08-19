# MAP - Charting Student Math Misunderstandings
# Complete Kaggle Submission Notebook
# ======================================

# Cell 1: Install and Import Dependencies
# ======================================

# Install required packages
!pip install transformers torch pandas numpy scikit-learn tqdm

# Import libraries
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
import re
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModel, AutoConfig
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

print("🚀 Dependencies loaded successfully!")

# Cell 2: Configuration
# =====================

class Config:
    """Configuration for MAP Competition."""
    
    # Model settings
    MODEL_NAME = "microsoft/DialoGPT-medium"
    MAX_LENGTH = 256
    BATCH_SIZE = 8
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 3
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Data settings
    TRAIN_PATH = "/kaggle/input/map-charting-student-math-misunderstandings/train.csv"
    TEST_PATH = "/kaggle/input/map-charting-student-math-misunderstandings/test.csv"
    
    # Categories and Misconceptions
    CATEGORIES = [
        "True_Correct", "True_Misconception", "True_Neither",
        "False_Correct", "False_Misconception", "False_Neither"
    ]
    
    MISCONCEPTIONS = [
        "NA", "Incomplete", "Overgeneralization", 
        "Procedural", "Conceptual", "Representational"
    ]
    
    def get_label_mapping(self):
        return {
            "categories": self.CATEGORIES,
            "misconceptions": self.MISCONCEPTIONS
        }

# Initialize configuration
config = Config()

print(f"📊 Device: {config.DEVICE}")
print(f"🤖 Model: {config.MODEL_NAME}")
print(f"📁 Train data: {config.TRAIN_PATH}")
print(f"📁 Test data: {config.TEST_PATH}")

# Cell 3: Data Loading and Preprocessing
# =====================================

class TextPreprocessor:
    """Text preprocessing utilities for MAP competition data."""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text."""
        if pd.isna(text) or text is None:
            return ""
        text = re.sub(r'\s+', ' ', text.strip())
        text = text.replace('\n', ' ').replace('\t', ' ')
        return text

class MAPDataset(Dataset):
    """MAP Competition Dataset for training and inference."""
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer: AutoTokenizer,
        is_training: bool = True,
        max_length: int = 256,
        label_mapping: Optional[Dict] = None
    ):
        self.data = data.copy()
        self.tokenizer = tokenizer
        self.is_training = is_training
        self.max_length = max_length
        
        if label_mapping is None:
            label_mapping = config.get_label_mapping()
        
        self.categories = label_mapping['categories']
        self.misconceptions = label_mapping['misconceptions']
        self.category_to_id = {cat: idx for idx, cat in enumerate(self.categories)}
        self.misconception_to_id = {mis: idx for idx, mis in enumerate(self.misconceptions)}
        
        # Create combined label mapping
        self.combined_label_to_id = {}
        for cat in self.categories:
            for mis in self.misconceptions:
                combined = f"{cat}:{mis}"
                self.combined_label_to_id[combined] = len(self.combined_label_to_id)
        
        self._preprocess_data()
        logger.info(f"Dataset initialized with {len(self.data)} samples")
    
    def _preprocess_data(self):
        """Preprocess the dataset."""
        # Clean text
        self.data['cleaned_question'] = self.data['QuestionText'].apply(TextPreprocessor.clean_text)
        self.data['cleaned_answer'] = self.data['MC_Answer'].apply(TextPreprocessor.clean_text)
        self.data['cleaned_explanation'] = self.data['StudentExplanation'].apply(TextPreprocessor.clean_text)
        
        # Combine text for model input
        self.data['combined_text'] = self.data.apply(
            lambda row: f"Question: {row['cleaned_question']} Answer: {row['cleaned_answer']} Explanation: {row['cleaned_explanation']}",
            axis=1
        )
        
        if self.is_training:
            self._create_labels()
    
    def _create_labels(self):
        """Create labels for training data."""
        # Map categories and misconceptions to IDs
        self.data['category_id'] = self.data['Category'].map(self.category_to_id)
        self.data['misconception_id'] = self.data['Misconception'].map(self.misconception_to_id)
        
        # Create combined labels
        self.data['combined_label'] = self.data.apply(
            lambda row: f"{row['Category']}:{row['Misconception']}", axis=1
        )
        self.data['combined_label_id'] = self.data['combined_label'].map(self.combined_label_to_id)
        
        # Create one-hot encoded labels
        num_combined_labels = len(self.combined_label_to_id)
        self.data['labels'] = self.data['combined_label_id'].apply(
            lambda x: self._create_one_hot(x, num_combined_labels)
        )
    
    def _create_one_hot(self, label_id: int, num_labels: int) -> List[int]:
        """Create one-hot encoded label."""
        one_hot = [0] * num_labels
        if label_id is not None and not pd.isna(label_id) and isinstance(label_id, (int, np.integer)):
            label_id = int(label_id)
            if 0 <= label_id < num_labels:
                one_hot[label_id] = 1
        return one_hot
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.iloc[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            row['combined_text'],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }
        
        # Add labels for training
        if self.is_training:
            item['labels'] = torch.tensor(row['labels'], dtype=torch.float32)
            
            # Handle NaN values in label IDs
            category_id = row['category_id'] if not pd.isna(row['category_id']) else 0
            misconception_id = row['misconception_id'] if not pd.isna(row['misconception_id']) else 0
            combined_label_id = row['combined_label_id'] if not pd.isna(row['combined_label_id']) else 0
            
            item['category_id'] = torch.tensor(int(category_id), dtype=torch.long)
            item['misconception_id'] = torch.tensor(int(misconception_id), dtype=torch.long)
            item['combined_label_id'] = torch.tensor(int(combined_label_id), dtype=torch.long)
        
        return item

# Load data
print("📊 Loading competition data...")
train_data = pd.read_csv(config.TRAIN_PATH)
test_data = pd.read_csv(config.TEST_PATH)

print(f"✅ Data loading complete!")
print(f"📈 Training samples: {len(train_data)}")
print(f"📈 Test samples: {len(test_data)}")

# Cell 4: Model Architecture
# ==========================

class MAPModel(nn.Module):
    """MAP Competition Model for multi-task classification."""
    
    def __init__(
        self,
        model_name: str = "microsoft/DialoGPT-medium",
        num_categories: int = 6,
        num_misconceptions: int = 6,
        dropout: float = 0.1,
        max_length: int = 256
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_categories = num_categories
        self.num_misconceptions = num_misconceptions
        self.max_length = max_length
        
        # Load pre-trained model
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        
        # Get hidden size from model config
        hidden_size = self.config.hidden_size
        
        # Combined classifier for joint prediction
        self.combined_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_categories * num_misconceptions)
        )
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"MAPModel initialized with {hidden_size} hidden size")
    
    def _init_weights(self):
        """Initialize classification head weights."""
        for layer in self.combined_classifier:
            if isinstance(layer, nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    torch.nn.init.constant_(layer.bias, 0)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """Forward pass of the model."""
        # Encode input
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Mean pooling
        last_hidden_state = encoder_outputs.last_hidden_state
        pooled_output = torch.mean(last_hidden_state, dim=1)
        
        # Combined classifier
        combined_logits = self.combined_classifier(pooled_output)
        
        # Reshape combined logits
        batch_size = combined_logits.size(0)
        combined_logits = combined_logits.view(batch_size, self.num_categories * self.num_misconceptions)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(combined_logits, labels.float())
        
        return {
            'combined_logits': combined_logits,
            'loss': loss
        }

def create_model(
    model_name: str = "microsoft/DialoGPT-medium",
    num_categories: int = 6,
    num_misconceptions: int = 6,
    device: str = "cpu",
    **kwargs
) -> MAPModel:
    """Factory function to create a MAP model."""
    model = MAPModel(
        model_name=model_name,
        num_categories=num_categories,
        num_misconceptions=num_misconceptions,
        **kwargs
    )
    model.to(device)
    return model

def create_tokenizer(model_name: str = "microsoft/DialoGPT-medium") -> AutoTokenizer:
    """Create tokenizer for the model."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Add padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return tokenizer

# Create model and tokenizer
print("🤖 Creating model architecture...")
label_mapping = config.get_label_mapping()
num_categories = len(label_mapping['categories'])
num_misconceptions = len(label_mapping['misconceptions'])

model = create_model(
    model_name=config.MODEL_NAME,
    num_categories=num_categories,
    num_misconceptions=num_misconceptions,
    device=config.DEVICE,
    max_length=config.MAX_LENGTH
)

tokenizer = create_tokenizer(config.MODEL_NAME)

print(f"✅ Model created successfully!")
print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Cell 5: Training Pipeline
# =========================

def create_dataloaders(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    tokenizer: AutoTokenizer,
    batch_size: int = 8,
    val_split: float = 0.2,
    max_length: int = 256,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test dataloaders."""
    
    # Split train data into train and validation
    train_split, val_split_data = train_test_split(
        train_data, 
        test_size=val_split, 
        random_state=random_state,
        stratify=train_data['Category'] if 'Category' in train_data.columns else None
    )
    
    # Create datasets
    train_dataset = MAPDataset(
        train_split,
        tokenizer=tokenizer,
        is_training=True,
        max_length=max_length
    )
    
    val_dataset = MAPDataset(
        val_split_data,
        tokenizer=tokenizer,
        is_training=True,
        max_length=max_length
    )
    
    test_dataset = MAPDataset(
        test_data,
        tokenizer=tokenizer,
        is_training=False,  # No labels for test
        max_length=max_length
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Disable multiprocessing for Kaggle
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, test_loader

def train_epoch(
    model: MAPModel,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0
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
        
        loss = outputs['loss']
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / num_batches
    return avg_loss

def validate_epoch(
    model: MAPModel,
    val_loader: DataLoader,
    device: str,
    epoch: int
) -> float:
    """Validate for one epoch."""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc=f"Validation Epoch {epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            
            loss = outputs['loss']
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / num_batches
    return avg_loss

def train_model(
    model: MAPModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 3,
    learning_rate: float = 2e-5,
    device: str = "cpu"
) -> Dict[str, List[float]]:
    """Train the model."""
    print(f"🎯 Starting training for {num_epochs} epochs...")
    
    # Setup optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch)
        
        # Validation
        val_loss = validate_epoch(model, val_loader, device, epoch)
        
        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f"Epoch {epoch + 1} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pt')
            print(f"  ✅ New best model saved! (Val Loss: {val_loss:.4f})")
    
    print(f"\n🎉 Training completed!")
    print(f"📊 Best validation loss: {best_val_loss:.4f}")
    
    return history

# Create dataloaders
print("📦 Creating dataloaders...")
train_loader, val_loader, test_loader = create_dataloaders(
    train_data=train_data,
    test_data=test_data,
    tokenizer=tokenizer,
    batch_size=config.BATCH_SIZE,
    val_split=0.2,
    max_length=config.MAX_LENGTH
)

# Train the model
print("🚀 Starting model training...")
history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    num_epochs=config.NUM_EPOCHS,
    learning_rate=config.LEARNING_RATE,
    device=config.DEVICE
)

print(f"✅ Training completed successfully!")

# Cell 6: Prediction Generation
# =============================

def generate_predictions(
    model: MAPModel,
    test_loader: DataLoader,
    test_data: pd.DataFrame,
    label_mapping: Dict,
    device: str = "cpu",
    top_k: int = 3,
    threshold: float = 0.1
) -> List[List[str]]:
    """Generate predictions for test set."""
    print("🔮 Generating predictions...")
    
    model.eval()
    all_predictions = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Generating predictions")):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Get probabilities
            probs = torch.sigmoid(outputs['combined_logits'])
            
            # Get top-k predictions for each sample
            batch_size = probs.size(0)
            for i in range(batch_size):
                sample_probs = probs[i]
                
                # Get top-k indices
                top_indices = torch.argsort(sample_probs, descending=True)[:top_k]
                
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
                
                # Pad to top_k predictions if needed
                while len(predictions) < top_k:
                    predictions.append(predictions[0])  # Repeat first prediction
                
                all_predictions.append(predictions[:top_k])  # Take only top_k
    
    print(f"  ✅ Generated {len(all_predictions)} predictions")
    return all_predictions

def create_submission_file(
    predictions: List[List[str]],
    test_data: pd.DataFrame,
    output_path: str = "submission.csv"
) -> pd.DataFrame:
    """Create submission file in the required format."""
    print(f"📄 Creating submission file...")
    
    submission_data = []
    for i, pred_list in enumerate(predictions):
        row_id = test_data.iloc[i]['row_id']
        pred_string = " ".join(pred_list)
        submission_data.append({
            'row_id': row_id,
            'Category:Misconception': pred_string
        })
    
    submission_df = pd.DataFrame(submission_data)
    
    # Save to file
    submission_df.to_csv(output_path, index=False)
    print(f"  ✅ Submission saved to {output_path}")
    
    return submission_df

def validate_submission_format(submission_df: pd.DataFrame) -> bool:
    """Validate submission format."""
    print("🔍 Validating submission format...")
    
    # Check required columns
    required_columns = ['row_id', 'Category:Misconception']
    missing_columns = set(required_columns) - set(submission_df.columns)
    if missing_columns:
        print(f"  ❌ Missing required columns: {missing_columns}")
        return False
    
    # Check for duplicate row_ids
    duplicates = submission_df['row_id'].duplicated().sum()
    if duplicates > 0:
        print(f"  ❌ Found {duplicates} duplicate row_ids")
        return False
    
    # Check prediction format
    invalid_format = 0
    for _, row in submission_df.iterrows():
        pred = row['Category:Misconception']
        if pd.notna(pred):
            predictions = str(pred).split()
            for pred_item in predictions:
                if ':' not in pred_item:
                    invalid_format += 1
                    break
    
    if invalid_format > 0:
        print(f"  ❌ Found {invalid_format} predictions with invalid format (missing ':')")
        return False
    
    print(f"  ✅ Submission format is valid!")
    return True

# Load best model
print("🤖 Loading best trained model...")
model.load_state_dict(torch.load('best_model.pt', map_location=config.DEVICE))
model.eval()

# Generate predictions
print("🎯 Generating predictions for test set...")
label_mapping = config.get_label_mapping()
predictions = generate_predictions(
    model=model,
    test_loader=test_loader,
    test_data=test_data,
    label_mapping=label_mapping,
    device=config.DEVICE,
    top_k=3,
    threshold=0.1
)

# Create submission file
submission_df = create_submission_file(
    predictions=predictions,
    test_data=test_data,
    output_path="submission.csv"
)

# Validate submission format
is_valid = validate_submission_format(submission_df)

# Display sample predictions
print(f"\n📋 Sample Predictions:")
for i in range(min(5, len(submission_df))):
    row = submission_df.iloc[i]
    print(f"  Row {row['row_id']}: {row['Category:Misconception']}")

print(f"\n🎉 Prediction generation completed!")
print(f"📊 Total predictions: {len(predictions)}")
print(f"📄 Submission file: submission.csv")
print(f"✅ Format validation: {'PASSED' if is_valid else 'FAILED'}")

# Save submission for Kaggle
if is_valid:
    print(f"\n🚀 Ready for Kaggle submission!")
    print(f"📁 File: submission.csv")
else:
    print(f"\n⚠️  Please fix submission format issues before submitting to Kaggle.")

# Cell 7: Final Summary
# =====================

print("\n" + "="*50)
print("🎯 MAP COMPETITION SUBMISSION COMPLETE!")
print("="*50)
print(f"📊 Model: {config.MODEL_NAME}")
print(f"📈 Training samples: {len(train_data)}")
print(f"📈 Test samples: {len(test_data)}")
print(f"🤖 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"📄 Submission file: submission.csv")
print(f"✅ Status: {'READY FOR SUBMISSION' if is_valid else 'NEEDS FIXING'}")
print("="*50)
