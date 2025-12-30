"""
Module for making predictions using trained models
"""
import pandas as pd
import numpy as np


def predict(model, input_data):
    """
    Make a prediction for a single input
    
    Args:
        model: Trained model
        input_data (pd.DataFrame or dict): Input data for prediction
        
    Returns:
        tuple: (prediction, probability)
    """
    # Convert dict to DataFrame if needed
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    return prediction, probability


def predict_batch(model, input_data):
    """
    Make predictions for multiple inputs
    
    Args:
        model: Trained model
        input_data (pd.DataFrame): Input data for prediction
        
    Returns:
        tuple: (predictions, probabilities)
    """
    predictions = model.predict(input_data)
    probabilities = model.predict_proba(input_data)
    
    return predictions, probabilities


def get_prediction_probability(model, input_data, class_index=None):
    """
    Get prediction probability for a specific class or all classes
    
    Args:
        model: Trained model
        input_data (pd.DataFrame or dict): Input data for prediction
        class_index (int): Index of the class. If None, returns all probabilities
        
    Returns:
        float or np.array: Probability value(s)
    """
    # Convert dict to DataFrame if needed
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    
    probabilities = model.predict_proba(input_data)[0]
    
    if class_index is not None:
        return probabilities[class_index]
    else:
        return probabilities


def format_prediction_result(prediction, probability, class_names=None):
    """
    Format prediction result in a readable format
    
    Args:
        prediction: Predicted class
        probability: Probability array
        class_names (list): List of class names. If None, uses indices
        
    Returns:
        dict: Formatted prediction result
    """
    # تحديد أسماء الفئات بناءً على القيمة
    # 0 = لا يوجد احتمال حصول جلطة
    # 1 = احتمالية حصول جلطة
    stroke_labels = {
        0: "لا يوجد احتمال حصول جلطة",
        1: "احتمالية حصول جلطة",
        "0": "لا يوجد احتمال حصول جلطة",
        "1": "احتمالية حصول جلطة"
    }
    
    if class_names is None:
        # استخدام الأسماء الافتراضية للجلطة
        class_names = []
        for i in range(len(probability)):
            if i in stroke_labels:
                class_names.append(stroke_labels[i])
            elif str(i) in stroke_labels:
                class_names.append(stroke_labels[str(i)])
            else:
                class_names.append(f"Class {i}")
    else:
        # تحويل الأسماء الرقمية إلى أسماء واضحة
        new_class_names = []
        for name in class_names:
            if name in stroke_labels:
                new_class_names.append(stroke_labels[name])
            elif name in ["0", "1"]:
                new_class_names.append(stroke_labels[name])
            else:
                new_class_names.append(name)
        class_names = new_class_names
    
    # تحويل prediction إلى اسم واضح
    prediction_label = None
    # محاولة الحصول على التسمية من stroke_labels
    if prediction in stroke_labels:
        prediction_label = stroke_labels[prediction]
    elif str(prediction) in stroke_labels:
        prediction_label = stroke_labels[str(prediction)]
    
    # إذا لم يتم العثور على تسمية، استخدم class_names
    if prediction_label is None:
        try:
            pred_idx = int(prediction)
            if pred_idx < len(class_names):
                prediction_label = class_names[pred_idx]
            else:
                prediction_label = str(prediction)
        except (ValueError, TypeError):
            prediction_label = str(prediction)
    
    # دائماً نعرض احتمالية الجلطة (class 1) بغض النظر عن التنبؤ
    # إذا كان probability array يحتوي على class 1، استخدمه
    # وإلا استخدم probability للفئة المتوقعة
    stroke_probability = 0.0
    if len(probability) > 1:
        # النموذج ثنائي الفئات: [لا جلطة, جلطة]
        # probability[0] = احتمالية "لا جلطة"
        # probability[1] = احتمالية "جلطة"
        stroke_probability = float(probability[1])
    else:
        # نموذج أحادي الفئة - نعتبر probability[0] هي احتمالية الفئة المتوقعة
        # إذا كانت prediction = 1، فالاحتمالية هي probability[0]
        # إذا كانت prediction = 0، فالاحتمالية هي 1 - probability[0]
        stroke_probability = float(probability[0] if prediction == 1 else (1.0 - probability[0]))
    
    # تحديث prediction و prediction_label بناءً على احتمالية الجلطة
    # إذا كانت احتمالية الجلطة >= 0.5، فالنموذج يتنبأ بوجود جلطة
    # وإلا لا يوجد احتمال جلطة
    if stroke_probability >= 0.5:
        prediction = 1
        prediction_label = stroke_labels.get(1, "احتمالية حصول جلطة")
    else:
        prediction = 0
        prediction_label = stroke_labels.get(0, "لا يوجد احتمال حصول جلطة")
    
    result = {
        'prediction': int(prediction),
        'prediction_label': prediction_label,
        'probability': stroke_probability,  # احتمالية الجلطة
        'all_probabilities': {
            class_names[i] if i < len(class_names) else f"Class {i}": float(prob)
            for i, prob in enumerate(probability)
        }
    }
    
    return result

