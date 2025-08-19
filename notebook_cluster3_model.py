# Cluster 3: Model Architecture
# ===============================

class MAPModel(nn.Module):
    """
    MAP Competition Model for multi-task classification.
    
    This model performs three-step classification:
    1. Determines if selected answer is correct (True/False in Category)
    2. Assesses if explanation contains misconception (Correct/Misconception/Neither)
    3. Identifies specific misconception type
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/DialoGPT-medium",
        num_categories: int = 6,
        num_misconceptions: int = 6,
        dropout: float = 0.1,
        max_length: int = 256,
        freeze_encoder: bool = False
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_categories = num_categories
        self.num_misconceptions = num_misconceptions
        self.max_length = max_length
        
        # Load pre-trained model
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Get hidden size from model config
        hidden_size = self.config.hidden_size
        
        # Classification heads
        self.category_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_categories)
        )
        
        self.misconception_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_misconceptions)
        )
        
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
        
        logger.info(f"MAPModel initialized:")
        logger.info(f"  Base model: {model_name}")
        logger.info(f"  Categories: {num_categories}")
        logger.info(f"  Misconceptions: {num_misconceptions}")
        logger.info(f"  Hidden size: {hidden_size}")
        logger.info(f"  Max length: {max_length}")
    
    def _init_weights(self):
        """Initialize classification head weights."""
        for module in [self.category_classifier, self.misconception_classifier, self.combined_classifier]:
            for layer in module:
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
        """
        Forward pass of the model.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Ground truth labels [batch_size, num_combined_labels] (optional)
            
        Returns:
            Dictionary containing logits, predictions, and loss
        """
        # Encode input
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Use [CLS] token or mean pooling
        if hasattr(encoder_outputs, 'pooler_output') and encoder_outputs.pooler_output is not None:
            pooled_output = encoder_outputs.pooler_output
        else:
            # Mean pooling
            last_hidden_state = encoder_outputs.last_hidden_state
            pooled_output = torch.mean(last_hidden_state, dim=1)
        
        # Classification heads
        category_logits = self.category_classifier(pooled_output)
        misconception_logits = self.misconception_classifier(pooled_output)
        combined_logits = self.combined_classifier(pooled_output)
        
        # Reshape combined logits
        batch_size = combined_logits.size(0)
        combined_logits = combined_logits.view(batch_size, self.num_categories * self.num_misconceptions)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            # Multi-label classification loss
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(combined_logits, labels.float())
        
        return {
            'category_logits': category_logits,
            'misconception_logits': misconception_logits,
            'combined_logits': combined_logits,
            'loss': loss
        }
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        top_k: int = 3,
        threshold: float = 0.1,
        category_mapping: Optional[Dict[int, str]] = None,
        misconception_mapping: Optional[Dict[int, str]] = None,
        combined_mapping: Optional[Dict[int, str]] = None
    ):
        """
        Generate predictions with confidence scores.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            top_k: Number of top predictions to return
            threshold: Minimum confidence threshold
            category_mapping: Mapping from category IDs to names
            misconception_mapping: Mapping from misconception IDs to names
            combined_mapping: Mapping from combined label IDs to names
            
        Returns:
            Dictionary with predictions
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        # Apply sigmoid to get probabilities
        category_probs = torch.sigmoid(outputs['category_logits'])
        misconception_probs = torch.sigmoid(outputs['misconception_logits'])
        combined_probs = torch.sigmoid(outputs['combined_logits'])
        
        batch_size = combined_probs.size(0)
        predictions = []
        
        for i in range(batch_size):
            # Get top-k predictions for combined labels
            probs = combined_probs[i]
            top_indices = torch.argsort(probs, descending=True)[:top_k]
            
            # Filter by threshold
            valid_indices = [idx for idx in top_indices if probs[idx] >= threshold]
            if not valid_indices:
                # If no predictions meet threshold, take top 1
                valid_indices = [top_indices[0]]
            
            # Convert to label names if mapping provided
            if combined_mapping:
                pred_labels = [combined_mapping.get(idx.item(), f"label_{idx.item()}") for idx in valid_indices]
            else:
                pred_labels = [f"label_{idx.item()}" for idx in valid_indices]
            
            predictions.append(pred_labels)
        
        return {
            'category_logits': outputs['category_logits'],
            'misconception_logits': outputs['misconception_logits'],
            'combined_logits': outputs['combined_logits'],
            'combined_predictions': predictions
        }

def create_model(
    model_name: str = "microsoft/DialoGPT-medium",
    num_categories: int = 6,
    num_misconceptions: int = 6,
    device: str = "cpu",
    **kwargs
) -> MAPModel:
    """
    Factory function to create a MAP model.
    
    Args:
        model_name: Name of the pre-trained model
        num_categories: Number of category classes
        num_misconceptions: Number of misconception classes
        device: Device to load model on
        **kwargs: Additional arguments for MAPModel
        
    Returns:
        Initialized MAPModel
    """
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
print(f"📊 Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
