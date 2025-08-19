# Cluster 1: Setup and Dependencies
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
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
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
    SAMPLE_SUBMISSION_PATH = "/kaggle/input/map-charting-student-math-misunderstandings/sample_submission.csv"
    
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

print(f"🚀 MAP Competition Setup Complete!")
print(f"📊 Device: {config.DEVICE}")
print(f"🤖 Model: {config.MODEL_NAME}")
print(f"📁 Train data: {config.TRAIN_PATH}")
print(f"📁 Test data: {config.TEST_PATH}")
