"""
Module for loading and reading data from Excel files
"""
import pandas as pd
import os


def load_data(file_path):
    """
    Load data from Excel file
    
    Args:
        file_path (str): Path to the Excel file
        
    Returns:
        pd.DataFrame: Loaded dataframe
    """
    try:
        df = pd.read_excel(file_path)
        return df
    except Exception as e:
        raise Exception(f"Error loading data: {str(e)}")


def get_data_info(df):
    """
    Get basic information about the dataset
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        dict: Dictionary containing data information
    """
    info = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum()
    }
    return info


def display_data_preview(df, n_rows=10):
    """
    Display a preview of the data
    
    Args:
        df (pd.DataFrame): Input dataframe
        n_rows (int): Number of rows to display
        
    Returns:
        pd.DataFrame: Preview dataframe
    """
    return df.head(n_rows)


def get_numeric_columns(df):
    """
    Get list of numeric columns
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        list: List of numeric column names
    """
    return df.select_dtypes(include=['int64', 'float64']).columns.tolist()


def get_categorical_columns(df):
    """
    Get list of categorical columns
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        list: List of categorical column names
    """
    return df.select_dtypes(include=['object', 'category']).columns.tolist()

