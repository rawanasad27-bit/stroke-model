"""
Module for cleaning and preprocessing data
"""
import pandas as pd
import numpy as np


def clean_data(df, handle_missing='drop', handle_outliers=False):
    """
    Clean the dataset by handling missing values and outliers
    
    Args:
        df (pd.DataFrame): Input dataframe
        handle_missing (str): Method to handle missing values ('drop', 'mean', 'median', 'mode')
        handle_outliers (bool): Whether to handle outliers using IQR method
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    df_cleaned = df.copy()
    
    # Handle missing values
    if handle_missing == 'drop':
        df_cleaned = df_cleaned.dropna()
    elif handle_missing == 'mean':
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        df_cleaned[numeric_cols] = df_cleaned[numeric_cols].fillna(df_cleaned[numeric_cols].mean())
    elif handle_missing == 'median':
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        df_cleaned[numeric_cols] = df_cleaned[numeric_cols].fillna(df_cleaned[numeric_cols].median())
    elif handle_missing == 'mode':
        for col in df_cleaned.columns:
            df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mode()[0] if not df_cleaned[col].mode().empty else 0)
    
    # Handle outliers using IQR method
    if handle_outliers:
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = df_cleaned[col].quantile(0.25)
            Q3 = df_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_cleaned = df_cleaned[(df_cleaned[col] >= lower_bound) & (df_cleaned[col] <= upper_bound)]
    
    return df_cleaned


def prepare_features(df, target_column):
    """
    Prepare features and target for model training with automatic data cleaning
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_column (str): Name of the target column
        
    Returns:
        tuple: (X, y) where X is features and y is target
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe")
    
    # عمل نسخة من البيانات لتجنب تعديل الأصل
    df_work = df.copy()
    
    # إزالة الصفوف التي يكون فيها الهدف مفقود تماماً
    df_work = df_work.dropna(subset=[target_column])
    
    if len(df_work) == 0:
        raise ValueError(f"لا توجد بيانات صالحة في العمود '{target_column}' بعد إزالة القيم المفقودة")
    
    X = df_work.drop(columns=[target_column])
    y = df_work[target_column]
    
    # معالجة تلقائية لـ y
    # 1. تحويل القيم النصية إلى رقمية إذا أمكن
    try:
        if y.dtype == 'object':
            # محاولة تحويل القيم النصية إلى رقمية
            y_numeric = pd.to_numeric(y, errors='coerce')
            if y_numeric.notna().sum() / len(y) > 0.5:
                y = y_numeric
            else:
                # إذا كانت معظم القيم نصية، حولها إلى فئات (categories)
                y = y.astype(str).str.strip()
    except Exception:
        pass
    
    # 2. إزالة القيم المفقودة
    valid_mask = y.notna()
    y = y[valid_mask]
    X = X.loc[valid_mask]
    
    if len(y) == 0:
        raise ValueError(f"لا توجد بيانات صالحة بعد التنظيف")
    
    # 3. إذا كان العمود رقميًا ويحتوي على قيم فريدة كثيرة، حوله إلى فئات
    unique_ratio = len(y.unique()) / len(y) if len(y) > 0 else 0
    if unique_ratio > 0.5 and pd.api.types.is_numeric_dtype(y):
        # استخدام quantiles لتحويل الأرقام إلى فئات
        try:
            num_unique = len(y.unique())
            # تحديد عدد الفئات (بين 2 و 10)
            num_bins = min(10, max(2, num_unique // 2))
            
            if num_bins >= 2 and num_unique >= num_bins:
                # محاولة استخدام qcut أولاً
                try:
                    y_cut = pd.qcut(y, q=num_bins, duplicates='drop', labels=False)
                    # إذا أنتج NaN أو عدد فئات قليل، استخدم cut
                    if y_cut.isna().any() or y_cut.nunique() < 2:
                        raise ValueError("qcut failed")
                except (ValueError, Exception):
                    # استخدام cut كبديل
                    try:
                        y_cut = pd.cut(y, bins=num_bins, duplicates='drop', labels=False)
                    except:
                        # إذا فشل كلاهما، استخدم طريقة بسيطة
                        # تقسيم القيم إلى فئات متساوية
                        y_min, y_max = y.min(), y.max()
                        if y_max > y_min:
                            y_cut = ((y - y_min) / (y_max - y_min) * (num_bins - 1)).astype(int)
                        else:
                            y_cut = pd.Series([0] * len(y), index=y.index)
                
                # إزالة NaN إذا كانت موجودة
                if y_cut.isna().any():
                    # استبدال NaN بأكثر فئة تكراراً
                    valid_values = y_cut.dropna()
                    if len(valid_values) > 0:
                        most_common = valid_values.mode()[0] if len(valid_values.mode()) > 0 else 0
                        y_cut = y_cut.fillna(most_common)
                    else:
                        y_cut = y_cut.fillna(0)
                
                y = y_cut.astype(str)  # تحويل إلى نص للتصنيف
            else:
                # إذا كان عدد القيم الفريدة قليلاً، حولها مباشرة إلى نص
                y = y.astype(str)
        except Exception:
            # إذا فشل التحويل، حول القيم إلى نص مباشرة
            y = y.astype(str)
    
    # 4. إزالة الفئات التي لديها عينة واحدة فقط (تجميعها مع أقرب فئة)
    class_counts = y.value_counts()
    classes_with_one_sample = class_counts[class_counts == 1].index
    
    if len(classes_with_one_sample) > 0 and len(class_counts) > 2:
        # تجميع الفئات النادرة مع الفئة الأكثر تكراراً
        most_common_class = class_counts.index[0]
        for rare_class in classes_with_one_sample:
            y[y == rare_class] = most_common_class
    
    # معالجة X
    # 1. إزالة الأعمدة التي كلها قيم مفقودة
    X = X.dropna(axis=1, how='all')
    
    # 2. إزالة الصفوف التي كلها قيم مفقودة
    X = X.dropna(axis=0, how='all')
    
    # 3. محاذاة y مع X بعد التنظيف
    common_index = X.index.intersection(y.index)
    X = X.loc[common_index]
    y = y.loc[common_index]
    
    if len(X) == 0 or len(y) == 0:
        raise ValueError(f"لا توجد بيانات صالحة بعد التنظيف")
    
    # 4. معالجة القيم المفقودة في X (استخدام المتوسط للرقمية والمنوال للنصية)
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].mean())
            else:
                mode_value = X[col].mode()
                if len(mode_value) > 0:
                    X[col] = X[col].fillna(mode_value[0])
                else:
                    X[col] = X[col].fillna('unknown')
    
    # 5. تحويل الأعمدة النصية إلى رقمية (one-hot encoding)
    try:
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dummy_na=True)
    except Exception as e:
        # إذا فشل one-hot encoding، حاول تحويل كل عمود نصي إلى رقم
        for col in categorical_cols:
            try:
                X[col] = pd.to_numeric(X[col], errors='coerce')
                X[col] = X[col].fillna(X[col].mean())
            except:
                # إذا فشل، احذف العمود
                X = X.drop(columns=[col])
    
    # 6. إزالة الأعمدة التي تحتوي على قيم واحدة فقط
    for col in X.columns:
        if X[col].nunique() <= 1:
            X = X.drop(columns=[col])
    
    # 7. التأكد من أن y يحتوي على فئتين على الأقل
    unique_y = y.unique()
    if len(unique_y) < 2:
        # إذا كان فئة واحدة فقط، أضف فئة وهمية (نادر جداً)
        raise ValueError(f"العمود يحتوي على فئة واحدة فقط بعد المعالجة")
    
    # 8. إزالة القيم المفقودة النهائية
    final_mask = y.notna() & X.notna().all(axis=1)
    X = X[final_mask]
    y = y[final_mask]
    
    if len(X) == 0 or len(y) == 0:
        raise ValueError(f"لا توجد بيانات صالحة بعد المعالجة النهائية")
    
    if len(X.columns) == 0:
        raise ValueError(f"لا توجد ميزات صالحة للتدريب بعد المعالجة")
    
    return X, y


def encode_categorical_features(df, columns=None):
    """
    Encode categorical features using one-hot encoding
    
    Args:
        df (pd.DataFrame): Input dataframe
        columns (list): List of columns to encode. If None, encodes all categorical columns
        
    Returns:
        pd.DataFrame: Dataframe with encoded features
    """
    if columns is None:
        columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    df_encoded = pd.get_dummies(df, columns=columns, drop_first=True)
    return df_encoded


def clean_specific_column(df, column_name, method='drop'):
    """
    تنظيف عمود محدد فقط
    
    Args:
        df (pd.DataFrame): Input dataframe
        column_name (str): اسم العمود المراد تنظيفه
        method (str): طريقة التنظيف ('drop', 'mean', 'median', 'mode')
        
    Returns:
        pd.DataFrame: Dataframe مع تنظيف العمود المحدد
    """
    df_cleaned = df.copy()
    
    if column_name not in df_cleaned.columns:
        return df_cleaned
    
    # معالجة القيم المفقودة في العمود المحدد فقط
    if method == 'drop':
        df_cleaned = df_cleaned.dropna(subset=[column_name])
    elif method == 'mean':
        if df_cleaned[column_name].dtype in ['int64', 'float64']:
            df_cleaned[column_name] = df_cleaned[column_name].fillna(df_cleaned[column_name].mean())
    elif method == 'median':
        if df_cleaned[column_name].dtype in ['int64', 'float64']:
            df_cleaned[column_name] = df_cleaned[column_name].fillna(df_cleaned[column_name].median())
    elif method == 'mode':
        mode_value = df_cleaned[column_name].mode()
        if not mode_value.empty:
            df_cleaned[column_name] = df_cleaned[column_name].fillna(mode_value[0])
    
    return df_cleaned


def prepare_target_column(y):
    """
    تنظيف وتحضير عمود الهدف (target) للتدريب
    
    Args:
        y (pd.Series): Target column
        
    Returns:
        tuple: (cleaned_y, error_message) where error_message is None if successful
    """
    y_clean = y.copy()
    
    # حذف القيم الفارغة
    y_clean = y_clean.dropna()
    
    if len(y_clean) == 0:
        return None, "جميع القيم فارغة"
    
    # محاولة تحويل البيانات المختلطة إلى نوع موحد
    try:
        # إذا كان النوع object، حاول تحويله
        if y_clean.dtype == 'object':
            # محاولة التحويل إلى رقم
            try:
                y_clean = pd.to_numeric(y_clean, errors='coerce')
                y_clean = y_clean.dropna()
                if len(y_clean) == 0:
                    return None, "لا يمكن تحويل البيانات إلى أرقام"
            except:
                # إذا فشل، اتركه نصياً (لكن يجب أن يكون فئات محدودة)
                pass
        
        # التحقق من عدد القيم الفريدة
        unique_count = len(y_clean.unique())
        total_count = len(y_clean)
        
        if unique_count == 0:
            return None, "لا توجد قيم فريدة"
        
        if unique_count == total_count:
            return None, f"كل قيمة فريدة ({unique_count}/{total_count}). غير مناسب للتصنيف"
        
        # التحقق من أن هناك على الأقل فئتين
        value_counts = y_clean.value_counts()
        if len(value_counts) < 2:
            return None, "يجب أن يكون هناك على الأقل فئتين مختلفتين"
        
        # التحقق من أن كل فئة لديها على الأقل عينة واحدة
        if value_counts.min() < 1:
            return None, "إحدى الفئات فارغة"
        
        return y_clean, None
        
    except Exception as e:
        return None, f"خطأ في تحضير البيانات: {str(e)}"