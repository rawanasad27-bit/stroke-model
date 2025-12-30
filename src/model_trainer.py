"""
Module for training and evaluating machine learning models
"""
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np


def _check_stratify(y, test_size):
    """
    Check if stratification is safe to use
    
    Args:
        y: Target variable
        test_size: Test size ratio
        
    Returns:
        bool: Whether to use stratify
    """
    use_stratify = False
    if len(y.unique()) > 1:
        class_counts = y.value_counts()
        min_class_count = class_counts.min()
        
        min_required = max(2, int(2 / (1 - test_size)) + 1)
        classes_with_enough_samples = (class_counts >= min_required).sum()
        total_classes = len(class_counts)
        
        if min_class_count >= min_required:
            if classes_with_enough_samples >= max(2, int(total_classes * 0.8)):
                use_stratify = True
    
    return use_stratify


def train_model(X, y, model_type='RF', test_size=0.2, random_state=42, n_estimators=100):
    """
    Train a classifier model (RF, MLP, or SVM)
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
        model_type (str): Type of model ('RF', 'MLP', 'SVM')
        test_size (float): Proportion of dataset to include in test split
        random_state (int): Random state for reproducibility
        n_estimators (int): Number of trees for RF (ignored for other models)
        
    Returns:
        tuple: (model, X_train, X_test, y_train, y_test, scaler)
    """
    # Check if stratification is safe to use
    use_stratify = _check_stratify(y, test_size)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y if use_stratify else None
    )
    
    scaler = None
    
    # Train the model based on type
    if model_type == 'RF':
        # Random Forest
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        model.fit(X_train, y_train)
    elif model_type == 'MLP':
        # Multi-Layer Perceptron
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=random_state)
        model.fit(X_train_scaled, y_train)
        # Return scaled data for consistency
        X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    elif model_type == 'SVM':
        # Support Vector Machine
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = SVC(probability=True, random_state=random_state)
        model.fit(X_train_scaled, y_train)
        # Return scaled data for consistency
        X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose from 'RF', 'MLP', 'SVM'")
    
    return model, X_train, X_test, y_train, y_test, scaler


def evaluate_model(model, X_test, y_test, scaler=None):
    """
    Evaluate the trained model
    
    Args:
        model: Trained model
        X_test: Test features (already scaled if needed)
        y_test: Test target
        scaler: Optional scaler (for models that need scaling)
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Classification report
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    return metrics


def save_model(model, file_path='models/trained_model.pkl'):
    """
    Save the trained model to disk
    
    Args:
        model: Trained model to save
        file_path (str): Path to save the model
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    joblib.dump(model, file_path)
    print(f"Model saved to {file_path}")


def load_model(file_path='models/trained_model.pkl'):
    """
    Load a trained model from disk
    
    Args:
        file_path (str): Path to the model file
        
    Returns:
        Trained model
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Model file not found: {file_path}")
    
    model = joblib.load(file_path)
    return model


def get_feature_importance(model, feature_names):
    """
    Get feature importance from the trained model
    
    Args:
        model: Trained model (RF, MLP, or SVM)
        feature_names (list): List of feature names
        
    Returns:
        pd.DataFrame: DataFrame with feature names and their importance scores
    """
    # For Random Forest, use feature_importances_
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    # For MLP, use coefficients from first layer
    elif hasattr(model, 'coefs_'):
        # MLP: average absolute weights from first layer
        importances = np.abs(model.coefs_[0]).mean(axis=1)
    # For SVM, use coefficients
    elif hasattr(model, 'coef_'):
        # SVM: average absolute coefficients across all classes
        if len(model.coef_.shape) > 1:
            importances = np.abs(model.coef_).mean(axis=0)
        else:
            importances = np.abs(model.coef_[0])
    else:
        # Default: equal importance
        importances = np.ones(len(feature_names)) / len(feature_names)
    
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return feature_importance_df

