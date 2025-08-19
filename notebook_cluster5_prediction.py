# Cluster 5: Prediction Generation
# =================================

def map_at_k(y_true: List[List[str]], y_pred: List[List[str]], k: int = 3) -> float:
    """
    Calculate Mean Average Precision at k (MAP@k).
    
    Args:
        y_true: List of lists containing true labels for each sample
        y_pred: List of lists containing predicted labels for each sample (up to k predictions)
        k: Number of predictions to consider (default: 3 for MAP@3)
    
    Returns:
        MAP@k score
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    
    if k <= 0:
        raise ValueError("k must be positive")
    
    ap_scores = []
    
    for true_labels, pred_labels in zip(y_true, y_pred):
        # Ensure we only consider up to k predictions
        pred_labels = pred_labels[:k]
        
        # Calculate average precision for this sample
        ap = average_precision_at_k(true_labels, pred_labels, k)
        ap_scores.append(ap)
    
    # Return mean of average precision scores
    return np.mean(ap_scores)

def average_precision_at_k(true_labels: List[str], pred_labels: List[str], k: int) -> float:
    """
    Calculate average precision at k for a single sample.
    
    Args:
        true_labels: List of true labels for this sample
        pred_labels: List of predicted labels (up to k)
        k: Number of predictions to consider
    
    Returns:
        Average precision at k
    """
    if not true_labels:
        return 0.0
    
    if not pred_labels:
        return 0.0
    
    # Convert to sets for easier comparison
    true_set = set(true_labels)
    pred_set = set(pred_labels[:k])
    
    # If no relevant predictions, return 0
    if not pred_set.intersection(true_set):
        return 0.0
    
    # Calculate precision at each position
    precisions = []
    correct_predictions = 0
    
    for i, pred in enumerate(pred_labels[:k]):
        if pred in true_set:
            correct_predictions += 1
            precision = correct_predictions / (i + 1)
            precisions.append(precision)
    
    # Return mean precision (average precision)
    return np.mean(precisions) if precisions else 0.0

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
