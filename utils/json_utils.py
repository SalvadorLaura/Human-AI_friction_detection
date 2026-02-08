#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON serialization utilities for handling numpy/pandas objects.
"""

import json
from typing import Any


def to_jsonable(obj: Any) -> Any:
    """
    Recursively converts objects to JSON-serializable format.
    
    Handles:
    - numpy scalars (int64, float64, bool_, etc.) -> native Python types
    - numpy arrays -> lists
    - pandas Timestamp/Timedelta -> ISO format strings
    - dicts -> recursively process values, convert keys to strings
    - lists/tuples/sets -> lists with recursively processed elements
    - fallback -> string representation
    
    Args:
        obj: Object to convert
        
    Returns:
        JSON-serializable version of the object
    """
    # Handle None and basic JSON-serializable types
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    
    # Handle numpy types (with optional import)
    try:
        import numpy as np
        
        # Numpy scalars
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return to_jsonable(obj.tolist())
            
    except ImportError:
        pass
    
    # Handle pandas types (with optional import)
    try:
        import pandas as pd
        
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, pd.Timedelta):
            return str(obj)
        elif hasattr(obj, 'item'):  # pandas scalars
            return to_jsonable(obj.item())
            
    except ImportError:
        pass
    
    # Handle collections
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_jsonable(item) for item in obj]
    elif isinstance(obj, set):
        return [to_jsonable(item) for item in obj]
    
    # Fallback to string representation
    return str(obj)


def safe_json_dump(obj: Any, fp, **kwargs) -> None:
    """
    Safely dump object to JSON file with conversion.
    
    Args:
        obj: Object to serialize
        fp: File pointer
        **kwargs: Additional arguments for json.dump
    """
    try:
        # Test serialization first
        json.dumps(to_jsonable(obj))
        # If successful, dump to file
        json.dump(to_jsonable(obj), fp, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to serialize object to JSON: {e}")


def safe_json_dumps(obj: Any, **kwargs) -> str:
    """
    Safely dump object to JSON string with conversion.
    
    Args:
        obj: Object to serialize
        **kwargs: Additional arguments for json.dumps
        
    Returns:
        JSON string
    """
    try:
        return json.dumps(to_jsonable(obj), **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to serialize object to JSON string: {e}")
