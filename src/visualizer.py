"""
Module for creating visualizations
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# محاولة استيراد مكتبات معالجة النص العربي
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_ARABIC_SUPPORT = True
except ImportError:
    HAS_ARABIC_SUPPORT = False
    print("Warning: arabic-reshaper or python-bidi not installed. Arabic text may not display correctly.")

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

# إعدادات للنص العربي - إصلاح مشكلة النص المعكوس
plt.rcParams['axes.unicode_minus'] = False  # إصلاح مشكلة علامة الطرح

# محاولة استخدام خط عربي إذا كان متوفراً
try:
    import matplotlib
    # قائمة بالخطوط التي تدعم العربية (مرتبة حسب الأولوية)
    arabic_fonts = ['Arial Unicode MS', 'Tahoma', 'Segoe UI', 'Arabic Typesetting',
                    'Microsoft YaHei', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
    matplotlib.rcParams['font.sans-serif'] = arabic_fonts
except Exception:
    pass


def reshape_arabic_text(text):
    """
    إعادة تشكيل النص العربي ليظهر بشكل صحيح في matplotlib
    """
    if not isinstance(text, str) or not text or not text.strip():
        return text

    # إذا لم تكن المكتبات مثبتة، أرجع النص كما هو
    if not HAS_ARABIC_SUPPORT:
        return text

    try:
        # التحقق من أن النص يحتوي على أحرف عربية
        has_arabic = any('\u0600' <= char <= '\u06FF' for char in text)
        if not has_arabic:
            return text
        
        # إعادة تشكيل النص العربي بشكل صحيح
        reshaped_text = arabic_reshaper.reshape(text)
        # تحويل إلى RTL (Right-to-Left)
        bidi_text = get_display(reshaped_text)
        return bidi_text
    except Exception as e:
        # في حالة الفشل، أرجع النص الأصلي
        return text


def plot_data_distribution(df, target_column, figsize=(18, 10)):
    """
    Plot the distribution of the target variable with improved styling and clear labels
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_column (str): Name of the target column
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: Figure object
    """
    # Create figure with better styling
    fig, ax = plt.subplots(figsize=figsize, facecolor='#f8f9fa')
    fig.patch.set_facecolor('#f8f9fa')
    
    # Check if numeric or categorical
    is_numeric = pd.api.types.is_numeric_dtype(df[target_column])
    
    if is_numeric:
        # For numeric data, use histogram with smart binning
        data = df[target_column].dropna()
        unique_count = data.nunique()
        
        # Determine optimal number of bins
        if unique_count > 100:
            # Too many unique values - use histogram bins
            bins = min(40, unique_count // 3)
            counts, bin_edges = np.histogram(data, bins=bins)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            
            # Create bars with better spacing and modern design
            x_pos = np.arange(len(bin_centers))
            bar_width = 0.75
            # Use gradient colors for better visual appeal
            bars = ax.bar(x_pos, counts, width=bar_width,
                         color='#4A90E2', edgecolor='#2E5C8A', linewidth=1.5, alpha=0.9)
            
            # Set x-axis labels - show fewer labels to avoid crowding
            num_labels = min(20, len(bin_centers))
            step = max(1, len(bin_centers) // num_labels)
            tick_positions = x_pos[::step]
            tick_labels = [f'{bin_centers[i]:.1f}' for i in range(0, len(bin_centers), step)]
            
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=11)
            
            # Set y-axis limits first to ensure proper positioning
            max_count = max(counts) if len(counts) > 0 else 1
            ax.set_ylim(bottom=0, top=max_count * 1.2)  # Add 20% space at top for labels
            
            # Add value labels on top of bars - show all significant bars clearly
            for i, (bar, count) in enumerate(zip(bars, counts)):
                if count > 0:
                    height = bar.get_height()
                    # Show labels for bars above a reasonable threshold
                    threshold = max(1, max_count * 0.03)  # At least 3% of max, or minimum 1
                    if count >= threshold:
                        # Calculate position above bar with consistent spacing
                        label_y = height + (max_count * 0.02)
                        font_size = 10
                        # Format number clearly
                        num_text = str(int(count))
                        # Add text with clear styling
                        text_obj = ax.text(bar.get_x() + bar.get_width()/2., label_y,
                                          num_text,
                                          ha='center', va='bottom', 
                                          fontsize=font_size, fontweight='bold',
                                          color='#000000',
                                          zorder=10)  # Ensure text is on top
                        # Add background box
                        text_obj.set_bbox(dict(boxstyle='round,pad=0.4', 
                                              facecolor='white', 
                                              alpha=1.0, 
                                              edgecolor='#4A90E2', 
                                              linewidth=1.5))
        elif unique_count > 20:
            # Medium number of unique values - show all but with better spacing
            value_counts = data.value_counts().sort_index()
            x_pos = np.arange(len(value_counts))
            bar_width = 0.7
            
            bars = ax.bar(x_pos, value_counts.values, width=bar_width,
                         color='#4A90E2', edgecolor='#2E5C8A', linewidth=1.5, alpha=0.9)
            
            # Set x-axis labels - show every nth to avoid crowding
            step = max(1, len(value_counts) // 25)
            tick_positions = x_pos[::step]
            tick_labels = [f'{val:.1f}' if isinstance(val, float) else f'{int(val)}' 
                          for val in value_counts.index[::step]]
            
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=10)
            
            # Set y-axis limits first to ensure proper positioning
            max_count = max(value_counts.values) if len(value_counts) > 0 else 1
            ax.set_ylim(bottom=0, top=max_count * 1.2)  # Add 20% space at top for labels
            
            # Add value labels on top of bars - show all significant bars clearly
            threshold = max(1, max_count * 0.03)  # At least 3% of max, or minimum 1
            for i, (bar, count) in enumerate(zip(bars, value_counts.values)):
                if count > 0:
                    height = bar.get_height()
                    # Show labels for bars above threshold
                    if count >= threshold:
                        label_y = height + (max_count * 0.02)
                        font_size = 10
                        # Format number clearly
                        num_text = str(int(count))
                        # Add text with clear styling
                        text_obj = ax.text(bar.get_x() + bar.get_width()/2., label_y,
                                          num_text,
                                          ha='center', va='bottom', 
                                          fontsize=font_size, fontweight='bold',
                                          color='#000000',
                                          zorder=10)  # Ensure text is on top
                        # Add background box
                        text_obj.set_bbox(dict(boxstyle='round,pad=0.4', 
                                              facecolor='white', 
                                              alpha=1.0, 
                                              edgecolor='#4A90E2', 
                                              linewidth=1.5))
        else:
            # Few unique values - show all clearly
            value_counts = data.value_counts().sort_index()
            x_pos = np.arange(len(value_counts))
            bar_width = 0.6
            
            bars = ax.bar(x_pos, value_counts.values, width=bar_width,
                         color='#4A90E2', edgecolor='#2E5C8A', linewidth=1.8, alpha=0.9)
            
            # Set x-axis labels - show all
            ax.set_xticks(x_pos)
            ax.set_xticklabels([f'{val:.1f}' if isinstance(val, float) else f'{int(val)}' 
                               for val in value_counts.index],
                              rotation=45, ha='right', fontsize=11)
            
            # Set y-axis limits first to ensure proper positioning
            max_count = max(value_counts.values) if len(value_counts) > 0 else 1
            ax.set_ylim(bottom=0, top=max_count * 1.2)  # Add 20% space at top for labels
            
            # Add value labels on top of bars - show all significant bars clearly
            threshold = max(1, max_count * 0.03)  # At least 3% of max, or minimum 1
            for i, (bar, count) in enumerate(zip(bars, value_counts.values)):
                if count > 0:
                    height = bar.get_height()
                    # Show labels for bars above threshold
                    if count >= threshold:
                        # Calculate position with consistent spacing
                        label_y = height + (max_count * 0.02)
                        font_size = 11
                        # Format number clearly
                        num_text = str(int(count))
                        # Add text with clear styling
                        text_obj = ax.text(bar.get_x() + bar.get_width()/2., label_y,
                                          num_text,
                                          ha='center', va='bottom', 
                                          fontsize=font_size, fontweight='bold',
                                          color='#000000',
                                          zorder=10)  # Ensure text is on top
                        # Add background box
                        text_obj.set_bbox(dict(boxstyle='round,pad=0.4', 
                                              facecolor='white', 
                                              alpha=1.0, 
                                              edgecolor='#4A90E2', 
                                              linewidth=1.5))
    else:
        # For categorical data
        value_counts = df[target_column].value_counts()
        x_pos = np.arange(len(value_counts))
        bar_width = 0.6
        
        bars = ax.bar(x_pos, value_counts.values, width=bar_width,
                     color='#4A90E2', edgecolor='#2E5C8A', linewidth=1.8, alpha=0.9)
        
        # Set x-axis labels
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(val)[:15] for val in value_counts.index],  # Truncate long labels
                          rotation=45, ha='right', fontsize=11)
        
        # Set y-axis limits first to ensure proper positioning
        max_count = max(value_counts.values) if len(value_counts) > 0 else 1
        ax.set_ylim(bottom=0, top=max_count * 1.2)  # Add 20% space at top for labels
        
        # Add value labels on top of bars - show all significant bars clearly
        threshold = max(1, max_count * 0.03)  # At least 3% of max, or minimum 1
        for i, (bar, count) in enumerate(zip(bars, value_counts.values)):
            if count > 0:
                height = bar.get_height()
                # Show labels for bars above threshold
                if count >= threshold:
                    # Calculate position with consistent spacing
                    label_y = height + (max_count * 0.02)
                    font_size = 11
                    # Format number clearly
                    num_text = str(int(count))
                    # Add text with clear styling
                    text_obj = ax.text(bar.get_x() + bar.get_width()/2., label_y,
                                      num_text,
                                      ha='center', va='bottom', 
                                      fontsize=font_size, fontweight='bold',
                                      color='#000000',
                                      zorder=10)  # Ensure text is on top
                    # Add background box
                    text_obj.set_bbox(dict(boxstyle='round,pad=0.4', 
                                          facecolor='white', 
                                          alpha=1.0, 
                                          edgecolor='#4A90E2', 
                                          linewidth=1.5))
    
    # Modern styling improvements
    ax.set_facecolor('white')
    
    # Title with better styling
    ax.set_title(reshape_arabic_text(f'{target_column} توزيع'), 
                fontsize=20, fontweight='bold', pad=30, color='#2c3e50',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f4f8', alpha=0.8, edgecolor='#4A90E2', linewidth=2))
    
    # Axis labels with better styling
    ax.set_xlabel(reshape_arabic_text(str(target_column)), fontsize=14, fontweight='bold', color='#34495e', labelpad=15)
    ax.set_ylabel(reshape_arabic_text('العدد'), fontsize=14, fontweight='bold', color='#34495e', labelpad=15)
    
    # Improve axis ticks
    ax.tick_params(axis='y', labelsize=12, colors='#34495e', width=1.5, length=6)
    ax.tick_params(axis='x', labelsize=11, colors='#34495e', width=1.5, length=6)
    
    # Add subtle grid for better readability
    ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.8, color='#e0e0e0', zorder=0)
    ax.grid(axis='x', alpha=0.1, linestyle='-', linewidth=0.5, color='#e0e0e0', zorder=0)
    ax.set_axisbelow(True)
    
    # Spines styling (remove top and right spines for cleaner look)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#bdc3c7')
    ax.spines['bottom'].set_color('#bdc3c7')
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    
    # Ensure y-axis starts from 0 (ylim already set in each branch above)
    if ax.get_ylim()[0] != 0:
        current_ylim = ax.get_ylim()
        ax.set_ylim(bottom=0, top=current_ylim[1])
    
    # Improve spacing with better padding
    plt.tight_layout(pad=4.0)
    return fig


def plot_correlation_matrix(df, figsize=(12, 10)):
    """
    Plot correlation matrix for numeric columns
    
    Args:
        df (pd.DataFrame): Input dataframe
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: Figure object
    """
    numeric_df = df.select_dtypes(include=[np.number])
    
    if numeric_df.empty or len(numeric_df.columns) < 2:
        return None
    
    fig, ax = plt.subplots(figsize=figsize)
    correlation_matrix = numeric_df.corr()
    
    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=1,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )
    ax.set_title(reshape_arabic_text('مصفوفة الارتباط'), fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_feature_importance(feature_importance_df, top_n=15, figsize=(10, 8)):
    """
    Plot feature importance
    
    Args:
        feature_importance_df (pd.DataFrame): DataFrame with feature names and importance scores
        top_n (int): Number of top features to display
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: Figure object
    """
    top_features = feature_importance_df.head(top_n)
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(range(len(top_features)), top_features['importance'], color='#2ecc71')
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels([reshape_arabic_text(str(feat)) for feat in top_features['feature']])
    ax.set_xlabel(reshape_arabic_text('الأهمية'), fontsize=12)
    ax.set_title(reshape_arabic_text(f'أهمية الميزات (Top {top_n})'), fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    return fig


def plot_prediction_probability(probabilities, class_names=None, figsize=(8, 6)):
    """
    Plot prediction probabilities as a bar chart
    
    Args:
        probabilities (np.array): Array of probabilities
        class_names (list): List of class names
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: Figure object
    """
    # تحديد أسماء الفئات الافتراضية للجلطة
    stroke_labels = {
        0: "لا يوجد احتمال حصول جلطة",
        1: "احتمالية حصول جلطة"
    }
    
    if class_names is None:
        # استخدام الأسماء الافتراضية للجلطة
        class_names = []
        for i in range(len(probabilities)):
            if i in stroke_labels:
                class_names.append(stroke_labels[i])
            else:
                class_names.append(f"الفئة {i}")
    else:
        # تحويل الأسماء الرقمية إلى أسماء واضحة
        new_class_names = []
        for name in class_names:
            try:
                idx = int(name)
                if idx in stroke_labels:
                    new_class_names.append(stroke_labels[idx])
                else:
                    new_class_names.append(name)
            except (ValueError, TypeError):
                # إذا كان النص يحتوي على "0" أو "1"
                if name == "0" or name == "لا يوجد احتمال حصول جلطة":
                    new_class_names.append(stroke_labels[0])
                elif name == "1" or name == "احتمالية حصول جلطة":
                    new_class_names.append(stroke_labels[1])
                else:
                    new_class_names.append(name)
        class_names = new_class_names

    # إعادة تشكيل النص العربي لكل تسمية
    class_names = [reshape_arabic_text(name) for name in class_names]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # اختيار الألوان بناءً على الفئة
    colors = []
    for i in range(len(probabilities)):
        if i == 0:
            colors.append('#2ecc71')  # أخضر - لا يوجد جلطة
        elif i == 1:
            colors.append('#e74c3c')  # أحمر - احتمالية جلطة
        else:
            colors.append('#3498db')  # أزرق للفئات الأخرى
    
    bars = ax.bar(range(len(probabilities)), probabilities, color=colors[:len(probabilities)])
    ax.set_xticks(range(len(probabilities)))
    
    # إعداد النص العربي بشكل صحيح
    # إعداد التسميات مع معالجة النص العربي
    ax.set_xticklabels(class_names, rotation=0, ha='center', fontsize=11)
    ax.set_ylabel(reshape_arabic_text('الاحتمالية'), fontsize=12)
    ax.set_title(reshape_arabic_text('احتمالية التنبؤ'), fontsize=14, fontweight='bold')
    
    # تحسين اتجاه النص (RTL)
    ax.yaxis.set_label_coords(-0.08, 0.5)  # تحريك تسمية Y-axis للجهة اليمنى
    ax.set_ylim([0, 1])
    
    # إضافة تسميات القيم على الأعمدة
    for i, (bar, prob) in enumerate(zip(bars, probabilities)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{prob:.2%}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # تحسين التنسيق
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    return fig


def plot_confusion_matrix(confusion_matrix, class_names=None, figsize=(8, 6)):
    """
    Plot confusion matrix
    
    Args:
        confusion_matrix (np.array): Confusion matrix
        class_names (list): List of class names
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: Figure object
    """
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(confusion_matrix))]

    class_names = [reshape_arabic_text(str(name)) for name in class_names]
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )
    ax.set_xlabel(reshape_arabic_text('التنبؤ'), fontsize=12)
    ax.set_ylabel(reshape_arabic_text('الحقيقة'), fontsize=12)
    ax.set_title(reshape_arabic_text('مصفوفة الارتباك'), fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_numeric_distribution(df, column, figsize=(10, 6)):
    """
    Plot distribution of a numeric column
    
    Args:
        df (pd.DataFrame): Input dataframe
        column (str): Name of the column
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    df[column].hist(bins=30, ax=ax, color='#3498db', edgecolor='black')
    ax.set_title(reshape_arabic_text(f'توزيع {column}'), fontsize=14, fontweight='bold')
    ax.set_xlabel(reshape_arabic_text(str(column)))
    ax.set_ylabel(reshape_arabic_text('التكرار'))
    plt.tight_layout()
    return fig

