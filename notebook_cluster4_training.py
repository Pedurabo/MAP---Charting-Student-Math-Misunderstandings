# Cluster 4: Training Pipeline
# =============================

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
    
    logger.info(f"Created dataloaders:")
    logger.info(f"  Train: {len(train_loader)} batches")
    logger.info(f"  Validation: {len(val_loader)} batches")
    logger.info(f"  Test: {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader

def train_epoch(
    model: MAPModel,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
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
    criterion: nn.Module,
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
    
    # Setup optimizer and loss function
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch)
        
        # Validation
        val_loss = validate_epoch(model, val_loader, criterion, device, epoch)
        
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
print(f"📈 Final training loss: {history['train_loss'][-1]:.4f}")
print(f"📈 Final validation loss: {history['val_loss'][-1]:.4f}")
