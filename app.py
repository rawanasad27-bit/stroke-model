import multipart
import fastapi.dependencies.utils
fastapi.dependencies.utils.multipart = multipart
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
import json
import base64
import io
#import matplotlib
#matplotlib.use('Agg')  # Non-interactive backend
#import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_data, get_data_info, display_data_preview
from src.data_cleaner import clean_data, prepare_features, clean_specific_column
from src.model_trainer import train_model, evaluate_model, save_model, load_model, get_feature_importance
from src.predictor import predict, format_prediction_result
from src.visualizer import (
    plot_data_distribution, plot_correlation_matrix,
    plot_feature_importance, plot_prediction_probability
)

# Initialize FastAPI app
app = FastAPI(title="Heart Stroke Prediction API", version="1.0.0")

# CORS middleware - Allow all origins for development
# Flutter Web needs explicit CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
    expose_headers=["*"],
    max_age=3600,
)

# Directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"

# Create directories
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

# In-memory storage for current session data
session_data = {
    "current_df": None,
    "current_df_cleaned": None,
    "trained_models": {}
}

# Load saved models from disk on startup
def load_saved_models():
    """Load all saved models from disk into session_data"""
    try:
        if not MODELS_DIR.exists():
            return

        # Get all .pkl files (excluding scaler files)
        model_files = [f for f in MODELS_DIR.glob("*.pkl") if "_scaler" not in f.name]

        for model_file in model_files:
            try:
                # Extract model_id from filename (remove .pkl extension)
                model_id = model_file.stem

                # Skip if already loaded
                if model_id in session_data["trained_models"]:
                    continue

                # Check if scaler exists
                scaler_file = MODELS_DIR / f"{model_id}_scaler.pkl"
                scaler_path = str(scaler_file) if scaler_file.exists() else None

                # Try to extract target_column and model_type from model_id
                # Format: "target_column_model_type"
                parts = model_id.rsplit("_", 1)
                if len(parts) == 2:
                    target_column = parts[0]
                    model_type = parts[1]
                else:
                    # Fallback: use model_id as target_column
                    target_column = model_id
                    model_type = "RF"  # Default

                # Load model to get feature names (if possible)
                try:
                    model = load_model(str(model_file))
                    # Try to get feature names from model
                    feature_names = []
                    if hasattr(model, 'feature_names_in_'):
                        feature_names = list(model.feature_names_in_)
                    elif hasattr(model, 'feature_importances_'):
                        # For tree-based models, we can't get feature names easily
                        # We'll need to load from training data or use a default
                        feature_names = []
                except:
                    feature_names = []

                # Store model info
                session_data["trained_models"][model_id] = {
                    "model_path": str(model_file),
                    "scaler_path": scaler_path,
                    "target_column": target_column,
                    "model_type": model_type,
                    "feature_names": feature_names,
                    "metrics": {
                        "accuracy": 0.0,
                        "precision": 0.0,
                        "recall": 0.0,
                        "f1_score": 0.0
                    }
                }
            except Exception as e:
                # Skip models that can't be loaded
                continue

        print(f"Loaded {len(session_data['trained_models'])} models from disk")
    except Exception as e:
        print(f"Error loading models: {e}")

# Load models on startup
load_saved_models()


# Pydantic Models
class TrainingConfig(BaseModel):
    target_column: Optional[str] = None  # None means train on all columns
    model_type: str  # RF, MLP, SVM
    test_size: float = 0.2
    n_estimators: int = 100


class PredictionInput(BaseModel):
    model_id: str
    features: Dict[str, float]


class CleanConfig(BaseModel):
    column_name: Optional[str] = None
    method: str = "drop"  # drop, mean, median, mode


# Helper function to convert figure to base64
def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Heart Stroke Prediction API", "version": "1.0.0"}

@app.options("/{full_path:path}")
async def options_handler(full_path: str):
    """Handle CORS preflight requests for Flutter Web"""
    return JSONResponse(
        status_code=200,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, HEAD, PATCH",
            "Access-Control-Allow-Headers": "*",
            "Access-Control-Max-Age": "3600",
        }
    )


@app.post("/api/data/upload")
async def upload_data(file: UploadFile = File(...)):
    """Upload Excel file and load data"""
    try:
        # Save uploaded file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Load data
        df = load_data(str(file_path))
        session_data["current_df"] = df

        # Get data info
        info = get_data_info(df)

        response_data = {
            "success": True,
            "filename": file.filename,
            "info": {
                "shape": list(info["shape"]),
                "columns": info["columns"],
                "missing_values": {k: int(v) for k, v in info["missing_values"].items()}
            }
        }

        # Return with CORS headers
        return JSONResponse(
            content=response_data,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "*",
                "Access-Control-Allow-Headers": "*",
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "*",
                "Access-Control-Allow-Headers": "*",
            }
        )


@app.get("/api/data/info")
async def get_data_info_endpoint():
    """Get information about currently loaded data"""
    if session_data["current_df"] is None:
        raise HTTPException(status_code=404, detail="No data loaded")

    df = session_data["current_df"]
    info = get_data_info(df)

    # Calculate mean values for numeric columns to use as default values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    mean_values = {}
    for col in numeric_cols:
        mean_val = df[col].mean()
        if pd.notna(mean_val):
            mean_values[col] = float(mean_val)

    return {
        "shape": list(info["shape"]),
        "columns": info["columns"],
        "missing_values": {k: int(v) for k, v in info["missing_values"].items()},
        "dtypes": {k: str(v) for k, v in info["dtypes"].items()},
        "row_count": len(df),
        "mean_values": mean_values  # Mean values for better defaults
    }


@app.get("/api/data/preview")
async def get_data_preview(n_rows: int = 10):
    """Get data preview"""
    if session_data["current_df"] is None:
        raise HTTPException(status_code=404, detail="No data loaded")

    df = session_data["current_df"]
    preview = display_data_preview(df, n_rows)

    # Convert to dict for JSON serialization
    return {
        "data": preview.fillna("").to_dict(orient="records"),
        "columns": list(preview.columns)
    }


@app.get("/api/data/row/{row_index}")
async def get_data_row(row_index: int):
    """Get a specific row by index"""
    df = session_data.get("current_df_cleaned") or session_data.get("current_df")
    if df is None:
        raise HTTPException(status_code=404, detail="No data loaded")

    if row_index < 0 or row_index >= len(df):
        raise HTTPException(status_code=400, detail=f"Row index {row_index} out of range. Valid range: 0-{len(df)-1}")

    row = df.iloc[row_index]

    # Convert to dict, handling NaN values
    row_dict = {}
    for col in df.columns:
        value = row[col]
        if pd.isna(value):
            row_dict[col] = None
        elif isinstance(value, (int, float)):
            row_dict[col] = float(value)
        else:
            row_dict[col] = str(value)

    return {
        "row_index": row_index,
        "data": row_dict
    }


@app.post("/api/data/clean")
async def clean_data_endpoint(config: CleanConfig):
    """Clean data"""
    if session_data["current_df"] is None:
        raise HTTPException(status_code=404, detail="No data loaded")

    df = session_data["current_df"]

    try:
        if config.column_name:
            # Clean specific column
            df_cleaned = clean_specific_column(df, config.column_name, config.method)
        else:
            # Clean all data
            df_cleaned = clean_data(df, handle_missing=config.method)

        session_data["current_df_cleaned"] = df_cleaned

        info = get_data_info(df_cleaned)
        return {
            "success": True,
            "shape": list(info["shape"]),
            "columns": info["columns"]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/models/train")
async def train_model_endpoint(config: TrainingConfig):
    """Train a model - supports both single column and all columns"""
    df = session_data.get("current_df_cleaned") or session_data.get("current_df")
    if df is None:
        raise HTTPException(status_code=404, detail="No data loaded")

    try:
        # If target_column is None, train on all columns
        if config.target_column is None:
            return _train_all_columns(df, config)
        else:
            return _train_single_column(df, config)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _train_single_column(df: pd.DataFrame, config: TrainingConfig) -> Dict:
    """Train model on single column"""
    # Prepare features
    X, y = prepare_features(df, config.target_column)

    # Train model
    model, X_train, X_test, y_train, y_test, scaler = train_model(
        X, y,
        model_type=config.model_type,
        test_size=config.test_size,
        n_estimators=config.n_estimators
    )

    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test, scaler)

    # Save model
    model_id = f"{config.target_column}_{config.model_type}"
    model_path = MODELS_DIR / f"{model_id}.pkl"
    save_model(model, str(model_path))

    # Save scaler if exists
    scaler_path = None
    if scaler is not None:
        scaler_path = MODELS_DIR / f"{model_id}_scaler.pkl"
        save_model(scaler, str(scaler_path))

    # Store model info
    session_data["trained_models"][model_id] = {
        "model_path": str(model_path),
        "scaler_path": str(scaler_path) if scaler_path else None,
        "target_column": config.target_column,
        "model_type": config.model_type,
        "feature_names": list(X.columns),
        "metrics": {
            "accuracy": float(metrics["accuracy"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1_score": float(metrics["f1_score"])
        }
    }

    return {
        "success": True,
        "model_id": model_id,
        "metrics": session_data["trained_models"][model_id]["metrics"],
        "feature_names": list(X.columns)
    }


def _train_all_columns(df: pd.DataFrame, config: TrainingConfig) -> Dict:
    """Train models on all columns automatically"""
    results = []
    total_columns = len(df.columns)
    successful_count = 0
    failed_count = 0

    for idx, column in enumerate(df.columns):
        try:
            # Try to prepare features
            try:
                X, y = prepare_features(df, column)
            except Exception as prep_error:
                # Skip column if preparation fails
                failed_count += 1
                continue

            # Check if data is valid
            if len(X) == 0 or len(y) == 0 or len(X.columns) == 0:
                failed_count += 1
                continue

            # Check if there are at least 2 classes
            unique_classes = y.unique()
            if len(unique_classes) < 2:
                failed_count += 1
                continue

            # Try to train even if there are issues - don't skip too easily

            # Train model
            try:
                model, X_train, X_test, y_train, y_test, scaler = train_model(
                    X, y,
                    model_type=config.model_type,
                    test_size=config.test_size,
                    n_estimators=config.n_estimators
                )
            except Exception as train_error:
                failed_count += 1
                continue

            # Evaluate model
            try:
                metrics = evaluate_model(model, X_test, y_test, scaler)
            except Exception as eval_error:
                failed_count += 1
                continue

            # Save model
            model_id = f"{column}_{config.model_type}"
            model_path = MODELS_DIR / f"{model_id}.pkl"
            save_model(model, str(model_path))

            # Save scaler if exists
            scaler_path = None
            if scaler is not None:
                scaler_path = MODELS_DIR / f"{model_id}_scaler.pkl"
                save_model(scaler, str(scaler_path))

            # Store model info
            session_data["trained_models"][model_id] = {
                "model_path": str(model_path),
                "scaler_path": str(scaler_path) if scaler_path else None,
                "target_column": column,
                "model_type": config.model_type,
                "feature_names": list(X.columns),
                "metrics": {
                    "accuracy": float(metrics["accuracy"]),
                    "precision": float(metrics["precision"]),
                    "recall": float(metrics["recall"]),
                    "f1_score": float(metrics["f1_score"])
                }
            }

            results.append({
                "model_id": model_id,
                "target_column": column,
                "metrics": session_data["trained_models"][model_id]["metrics"]
            })

            successful_count += 1

        except Exception as e:
            failed_count += 1
            continue

    return {
        "success": True,
        "trained_all": True,
        "total_columns": total_columns,
        "successful_count": successful_count,
        "failed_count": failed_count,
        "results": results
    }


@app.get("/api/models/list")
async def list_models():
    """List all trained models"""
    # Reload models from disk to ensure we have the latest
    load_saved_models()

    models = []
    for model_id, info in session_data["trained_models"].items():
        # If feature_names is empty, try to get from current data
        feature_names = info.get("feature_names", [])
        if not feature_names:
            # Try to get feature names from current data
            df = session_data.get("current_df_cleaned") or session_data.get("current_df")
            if df is not None:
                # Get all columns except target column
                target_col = info.get("target_column", "")
                feature_names = [col for col in df.columns if col != target_col]

        models.append({
            "model_id": model_id,
            "target_column": info["target_column"],
            "model_type": info["model_type"],
            "metrics": info["metrics"],
            "feature_names": feature_names
        })
    return {"models": models}


@app.post("/api/models/predict")
async def predict_endpoint(input_data: PredictionInput):
    """Make prediction"""
    # Reload models if not found (in case models were saved but not loaded)
    if input_data.model_id not in session_data["trained_models"]:
        load_saved_models()

    if input_data.model_id not in session_data["trained_models"]:
        available_models = list(session_data["trained_models"].keys())
        error_msg = f"النموذج غير موجود. Model ID: '{input_data.model_id}'."
        if available_models:
            error_msg += f" النماذج المتاحة: {', '.join(available_models[:5])}"
            if len(available_models) > 5:
                error_msg += f" و {len(available_models) - 5} نماذج أخرى"
        else:
            error_msg += " لا توجد نماذج مدربة. يرجى تدريب نموذج أولاً من شاشة التدريب."
        raise HTTPException(status_code=404, detail=error_msg)

    try:
        model_info = session_data["trained_models"][input_data.model_id]

        # Load model
        model = load_model(model_info["model_path"])

        # Load scaler if exists
        scaler = None
        if model_info["scaler_path"] and os.path.exists(model_info["scaler_path"]):
            scaler = load_model(model_info["scaler_path"])

        # Prepare input data
        feature_names = model_info.get("feature_names", [])

        # If feature_names is empty, try to get from current data
        if not feature_names:
            df = session_data.get("current_df_cleaned") or session_data.get("current_df")
            if df is not None:
                target_col = model_info.get("target_column", "")
                feature_names = [col for col in df.columns if col != target_col]

        # If still empty, use all features from input
        if not feature_names:
            feature_names = list(input_data.features.keys())

        # Build input dict with only the features the model expects
        input_dict = {}
        for feature in feature_names:
            if feature in input_data.features:
                value = input_data.features[feature]
                # Handle None, NaN, and invalid values
                if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
                    input_dict[feature] = 0.0
                else:
                    try:
                        input_dict[feature] = float(value)
                    except (ValueError, TypeError):
                        input_dict[feature] = 0.0
            else:
                input_dict[feature] = 0.0

        # Create DataFrame with only the expected features in the correct order
        input_df = pd.DataFrame([input_dict], columns=feature_names)

        # Scale if needed
        if scaler is not None:
            input_df = pd.DataFrame(
                scaler.transform(input_df),
                columns=feature_names
            )

        # Predict
        try:
            prediction, probability = predict(model, input_df)
        except Exception as pred_error:
            raise HTTPException(
                status_code=500,
                detail=f"خطأ في التنبؤ: {str(pred_error)}. تحقق من أن النموذج والبيانات متوافقة."
            )

        # Get feature importance to show which features contribute to stroke
        try:
            importance_df = get_feature_importance(model, feature_names)
            feature_importance_dict = dict(zip(importance_df['feature'], importance_df['importance']))
        except:
            feature_importance_dict = {}

        # Calculate normalized input values and feature contributions
        # Get original data statistics for comparison
        df = session_data.get("current_df_cleaned") or session_data.get("current_df")
        high_risk_features = []
        feature_contributions = {}

        if df is not None:
            for feature in feature_names:
                if feature in df.columns and feature in input_dict:
                    input_value = input_dict[feature]
                    # Get statistics from original data
                    feature_mean = df[feature].mean() if pd.api.types.is_numeric_dtype(df[feature]) else 0
                    feature_std = df[feature].std() if pd.api.types.is_numeric_dtype(df[feature]) else 1
                    feature_max = df[feature].max() if pd.api.types.is_numeric_dtype(df[feature]) else 0
                    feature_min = df[feature].min() if pd.api.types.is_numeric_dtype(df[feature]) else 0

                    # Check if value is high (above 75th percentile)
                    percentile_75 = df[feature].quantile(0.75) if pd.api.types.is_numeric_dtype(df[feature]) else 0
                    percentile_25 = df[feature].quantile(0.25) if pd.api.types.is_numeric_dtype(df[feature]) else 0

                    # Calculate contribution (importance * normalized_value)
                    importance = feature_importance_dict.get(feature, 0)
                    if feature_std > 0:
                        normalized_value = abs((input_value - feature_mean) / feature_std)
                    else:
                        normalized_value = 0

                    contribution = importance * normalized_value
                    # Convert numpy bool_ to Python bool for JSON serialization
                    is_high = bool(input_value > percentile_75)
                    is_low = bool(input_value < percentile_25)

                    feature_contributions[feature] = {
                        "value": float(input_value),
                        "mean": float(feature_mean),
                        "percentile_75": float(percentile_75),
                        "percentile_25": float(percentile_25),
                        "importance": float(importance),
                        "contribution": float(contribution),
                        "is_high": is_high,
                        "is_low": is_low
                    }

                    # Mark as high risk if value is high (above 75th percentile)
                    # بغض النظر عن الأهمية - نحسب فقط القيم المرتفعة
                    if input_value > percentile_75:
                        high_risk_features.append({
                            "feature": str(feature),
                            "value": float(input_value),
                            "percentile_75": float(percentile_75),
                            "normal_range": f"{float(percentile_25):.2f} - {float(percentile_75):.2f}",
                            "importance": float(importance)
                        })

        # Sort high risk features by contribution
        high_risk_features.sort(key=lambda x: x.get("importance", 0), reverse=True)

        # حساب عدد القيم المرتفعة (القيم فوق 75th percentile)
        high_value_count = len(high_risk_features)

        # تطبيق منطق التنبؤ بناءً على عدد القيم المرتفعة
        # 1. إذا القيم ضمن المعدل الطبيعي أو ارتفاع بقيمة واحدة فقط → لا جلطة (0%)
        # 2. إذا ارتفاع بقيمتين أو ثلاث → نسبة الجلطة 50%
        # 3. إذا ارتفاع بأكثر من ثلاث قيم → نسبة الجلطة 90%

        if high_value_count <= 1:
            # لا جلطة
            adjusted_probability = 0.0
            adjusted_prediction = 0
        elif high_value_count <= 3:
            # 2-3 قيم مرتفعة → 50%
            adjusted_probability = 0.5
            adjusted_prediction = 1
        else:
            # أكثر من 3 قيم مرتفعة → 90%
            adjusted_probability = 0.9
            adjusted_prediction = 1

        # تحديث probability array بناءً على القيم المعدلة
        if len(probability) > 1:
            # نموذج ثنائي الفئات
            probability = np.array([1.0 - adjusted_probability, adjusted_probability])
        else:
            # نموذج أحادي الفئة
            probability = np.array([adjusted_probability if adjusted_prediction == 1 else 1.0 - adjusted_probability])

        # تحديث prediction
        prediction = adjusted_prediction

        # Format result
        stroke_class_names = {
            0: "لا يوجد احتمال حصول جلطة",
            1: "احتمالية حصول جلطة"
        }
        class_names_list = [
            stroke_class_names.get(i, f"الفئة {i}")
            for i in range(len(probability))
        ]

        result = format_prediction_result(prediction, probability, class_names_list)

        # Convert all numpy types to Python native types for JSON serialization
        def convert_to_json_serializable(obj):
            """Convert numpy types to Python native types"""
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_json_serializable(item) for item in obj]
            else:
                return obj

        # Convert feature_contributions to ensure all values are JSON serializable
        feature_contributions_serializable = {}
        for key, value in feature_contributions.items():
            feature_contributions_serializable[str(key)] = convert_to_json_serializable(value)

        # Convert high_risk_features
        high_risk_features_serializable = []
        for feature in high_risk_features[:5]:
            high_risk_features_serializable.append(convert_to_json_serializable(feature))

        response_data = {
            "success": True,
            "prediction": int(result["prediction"]),
            "prediction_label": str(result["prediction_label"]),
            "probability": float(result["probability"]),
            "all_probabilities": {
                str(k): float(v) for k, v in result["all_probabilities"].items()
            },
            "high_risk_features": high_risk_features_serializable,
            "feature_contributions": feature_contributions_serializable,
            "input_values": {str(k): float(v) for k, v in input_dict.items()}
        }

        # Return with CORS headers
        return JSONResponse(
            content=response_data,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "*",
                "Access-Control-Allow-Headers": "*",
            }
        )
    except HTTPException:
        raise  # Re-raise HTTP exceptions as-is
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"خطأ في التنبؤ: {str(e)}",
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "*",
                "Access-Control-Allow-Headers": "*",
            }
        )


@app.get("/api/charts/distribution")
async def get_distribution_chart(target_column: str):
    """Get data distribution chart"""
    df = session_data.get("current_df_cleaned") or session_data.get("current_df")
    if df is None:
        raise HTTPException(status_code=404, detail="No data loaded")

    try:
        fig = plot_data_distribution(df, target_column)
        img_base64 = fig_to_base64(fig)
        return {"image": img_base64}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/charts/correlation")
async def get_correlation_chart():
    """Get correlation matrix chart"""
    df = session_data.get("current_df_cleaned") or session_data.get("current_df")
    if df is None:
        raise HTTPException(status_code=404, detail="No data loaded")

    try:
        fig = plot_correlation_matrix(df)
        if fig is None:
            raise HTTPException(status_code=400, detail="Not enough numeric columns")
        img_base64 = fig_to_base64(fig)
        return {"image": img_base64}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/charts/feature-importance")
async def get_feature_importance_chart(model_id: str):
    """Get feature importance chart"""
    if model_id not in session_data["trained_models"]:
        raise HTTPException(status_code=404, detail="Model not found")

    try:
        model_info = session_data["trained_models"][model_id]
        model = load_model(model_info["model_path"])
        feature_names = model_info["feature_names"]

        importance_df = get_feature_importance(model, feature_names)
        fig = plot_feature_importance(importance_df)
        img_base64 = fig_to_base64(fig)
        return {"image": img_base64}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/models/metrics/{model_id}")
async def get_model_metrics(model_id: str):
    """Get model metrics"""
    if model_id not in session_data["trained_models"]:
        raise HTTPException(status_code=404, detail="Model not found")

    return session_data["trained_models"][model_id]["metrics"]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
