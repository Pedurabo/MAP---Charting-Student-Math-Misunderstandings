# Cluster 2: Data Loading and Preprocessing
# ===========================================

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
    
    @staticmethod
    def extract_math_content(text: str) -> str:
        """Extract mathematical content from text."""
        if not text:
            return ""
        math_patterns = [
            r'\d+\.?\d*',  # Numbers
            r'[+\-*/=<>≤≥≠]',  # Mathematical operators
            r'[()\[\]{}]',  # Brackets
            r'\b(plus|minus|times|divided|equals|greater|less|than)\b'  # Math words
        ]
        math_content = []
        for pattern in math_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            math_content.extend(matches)
        return ' '.join(math_content)
    
    @staticmethod
    def get_text_features(text: str) -> Dict[str, Any]:
        """Extract text features."""
        if not text:
            return {
                'length': 0,
                'word_count': 0,
                'math_content': '',
                'has_numbers': False,
                'has_operators': False
            }
        
        cleaned = TextPreprocessor.clean_text(text)
        math_content = TextPreprocessor.extract_math_content(text)
        
        return {
            'length': len(cleaned),
            'word_count': len(cleaned.split()),
            'math_content': math_content,
            'has_numbers': bool(re.search(r'\d', text)),
            'has_operators': bool(re.search(r'[+\-*/=<>≤≥≠]', text))
        }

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
        logger.info(f"Categories: {len(self.categories)}")
        logger.info(f"Misconceptions: {len(self.misconceptions)}")
        logger.info(f"Combined labels: {len(self.combined_label_to_id)}")
    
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
        
        # Extract features
        self.data['text_features'] = self.data['combined_text'].apply(TextPreprocessor.get_text_features)
        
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
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'text_features': torch.tensor(list(row['text_features'].values()), dtype=torch.float32)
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

def load_data(train_path: str, test_path: str, sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and prepare data."""
    logger.info(f"Loading data from {train_path} and {test_path}")
    
    # Load data
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)
    
    # Sample data if requested
    if sample_size:
        train_data = train_data.sample(n=min(sample_size, len(train_data)), random_state=42)
        test_data = test_data.sample(n=min(sample_size//5, len(test_data)), random_state=42)
        logger.info(f"Sampled {len(train_data)} train and {len(test_data)} test samples")
    
    logger.info(f"Loaded {len(train_data)} train and {len(test_data)} test samples")
    logger.info(f"Train columns: {list(train_data.columns)}")
    logger.info(f"Test columns: {list(test_data.columns)}")
    
    return train_data, test_data

def analyze_data(data: pd.DataFrame, split_name: str = "dataset") -> Dict[str, Any]:
    """Analyze dataset characteristics."""
    logger.info(f"Data analysis for {split_name}:")
    
    analysis = {
        'split_name': split_name,
        'total_samples': len(data),
        'columns': list(data.columns)
    }
    
    # Text length analysis
    if 'QuestionText' in data.columns:
        question_lengths = data['QuestionText'].str.len()
        analysis['question_length'] = {
            'mean': question_lengths.mean(),
            'std': question_lengths.std(),
            'min': str(question_lengths.min()),
            'max': str(question_lengths.max())
        }
    
    if 'StudentExplanation' in data.columns:
        explanation_lengths = data['StudentExplanation'].str.len()
        analysis['explanation_length'] = {
            'mean': explanation_lengths.mean(),
            'std': explanation_lengths.std(),
            'min': str(explanation_lengths.min()),
            'max': str(explanation_lengths.max())
        }
    
    # Label distribution
    if 'Category' in data.columns:
        analysis['category_distribution'] = data['Category'].value_counts().to_dict()
    
    if 'Misconception' in data.columns:
        analysis['misconception_distribution'] = data['Misconception'].value_counts().to_dict()
    
    # Missing values
    missing_values = data.isnull().sum().to_dict()
    analysis['missing_values'] = {k: v for k, v in missing_values.items() if v > 0}
    
    logger.info(f"  Total samples: {analysis['total_samples']}")
    if analysis['missing_values']:
        logger.info(f"  Missing values: {analysis['missing_values']}")
    
    return analysis

# Load and analyze data
print("📊 Loading competition data...")
train_data, test_data = load_data(config.TRAIN_PATH, config.TEST_PATH)

print("🔍 Analyzing data...")
train_analysis = analyze_data(train_data, "train")
test_analysis = analyze_data(test_data, "test")

print(f"✅ Data loading complete!")
print(f"📈 Training samples: {len(train_data)}")
print(f"📈 Test samples: {len(test_data)}")
print(f"📊 Categories: {len(config.CATEGORIES)}")
print(f"📊 Misconceptions: {len(config.MISCONCEPTIONS)}")
