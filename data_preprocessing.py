#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de preprocesamiento de datos para detección de fricción conversacional.
Maneja la normalización, balanceo y división de datos de EmoWOZ.
"""

import os
import json
import hashlib
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EmoWOZPreprocessor:
    """Preprocesador para datos de EmoWOZ con manejo robusto de desbalanceo."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.emotion_to_friction_map = {
            0: 0, 5: 0, 6: 0,  # Neutral, Excited, Satisfied → No fricción
            2: 1,              # Dissatisfied → Fricción leve
            1: 2, 3: 2, 4: 2   # Fearful, Apologetic, Abusive → Alta fricción
        }
        
    def pseudo_user_id(self, seed: str) -> str:
        """Genera ID de usuario pseudoanónimo."""
        h = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
        return f"usr_{h}"
    
    def normalize_emowoz(self, input_path: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Normaliza dataset EmoWOZ completo.
        
        Returns:
            DataFrame normalizado y estadísticas de procesamiento
        """
        logger.info(f"Iniciando normalización de {input_path}")
        
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        rows = []
        stats = {"original_conversations": len(data), "processed_turns": 0}
        
        for conv_id, conv_data in data.items():
            logs = conv_data.get("log", [])
            user_id = self.pseudo_user_id(conv_id)
            
            for turn_id, turn in enumerate(logs):
                speaker = "user" if turn.get("emotion") else "assistant"
                
                # Extraer emoción final
                final_emotion = None
                final_sentiment = None
                for ann in turn.get("emotion", []):
                    if isinstance(ann, dict) and "emotion" in ann and "sentiment" in ann:
                        final_emotion = ann.get("emotion")
                        final_sentiment = ann.get("sentiment")
                
                row = {
                    "conversation_id": conv_id,
                    "turn_id": turn_id,
                    "speaker": speaker,
                    "text": turn.get("text", "").strip(),
                    "final_emotion": final_emotion,
                    "final_sentiment": final_sentiment,
                    "friction_score": self.emotion_to_friction_map.get(final_emotion),
                    "dialog_act": turn.get("dialog_act", {}),
                    "span_info": turn.get("span_info", []),
                    "assistant_id": "emo_woz",
                    "user_id": user_id
                }
                rows.append(row)
                stats["processed_turns"] += 1
        
        df = pd.DataFrame(rows)
        
        # Estadísticas adicionales
        stats.update({
            "final_conversations": df["conversation_id"].nunique(),
            "turns_with_emotion": df["final_emotion"].notna().sum(),
            "friction_distribution": df["friction_score"].value_counts().to_dict()
        })
        
        logger.info(f"Normalización completada: {stats}")
        return df, stats
    
    def advanced_train_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        División estratificada avanzada con manejo especial para clase minoritaria.
        """
        logger.info("Iniciando división estratificada avanzada")
        
        # Filtrar solo turnos con fricción definida
        df_filtered = df[df["friction_score"].notna()].copy()
        
        # Análisis por conversación para mantener coherencia
        conv_friction = df_filtered.groupby("conversation_id")["friction_score"].agg([
            'mean', 'max', 'count'
        ]).reset_index()
        
        # Clasificar conversaciones por nivel de fricción dominante
        conv_friction["dominant_friction"] = conv_friction["max"].astype(int)
        
        # División estratificada por conversación
        train_convs, temp_convs = train_test_split(
            conv_friction, 
            test_size=0.3, 
            stratify=conv_friction["dominant_friction"], 
            random_state=42
        )
        
        val_convs, test_convs = train_test_split(
            temp_convs, 
            test_size=0.5, 
            stratify=temp_convs["dominant_friction"], 
            random_state=42
        )
        
        # Crear datasets finales
        train_df = df_filtered[df_filtered["conversation_id"].isin(train_convs["conversation_id"])]
        val_df = df_filtered[df_filtered["conversation_id"].isin(val_convs["conversation_id"])]
        test_df = df_filtered[df_filtered["conversation_id"].isin(test_convs["conversation_id"])]
        
        logger.info(f"División completada - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def smart_balance_training_data(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Balanceo inteligente que combina oversampling y undersampling.
        """
        logger.info("Aplicando balanceo inteligente")
        
        class_counts = train_df["friction_score"].value_counts()
        logger.info(f"Distribución original: {class_counts.to_dict()}")
        
        # Estrategia híbrida:
        # 1. Oversample clase 2 (minoritaria extrema)
        # 2. Moderate undersample de clase 0 (mayoritaria)
        
        target_class_2 = min(200, class_counts.get(2, 0) * 4)  # Aumentar clase 2
        target_class_1 = class_counts.get(1, 0)  # Mantener clase 1
        target_class_0 = min(class_counts.get(0, 0), target_class_1 * 2)  # Reducir clase 0
        
        balanced_dfs = []
        
        for friction_class in [0, 1, 2]:
            class_data = train_df[train_df["friction_score"] == friction_class]
            
            if friction_class == 0:
                target_size = target_class_0
                replace = False  # Undersample
            elif friction_class == 1:
                target_size = target_class_1
                replace = False  # Mantener
            else:  # friction_class == 2
                target_size = target_class_2
                replace = True   # Oversample
            
            if len(class_data) > 0:
                balanced_class = resample(
                    class_data,
                    replace=replace,
                    n_samples=min(target_size, len(class_data) * 5) if replace else target_size,
                    random_state=42
                )
                balanced_dfs.append(balanced_class)
        
        balanced_df = pd.concat(balanced_dfs, ignore_index=True).sample(frac=1, random_state=42)
        
        final_counts = balanced_df["friction_score"].value_counts()
        logger.info(f"Distribución balanceada: {final_counts.to_dict()}")
        
        return balanced_df
    
    def save_datasets(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, 
                     output_dir: str) -> Dict[str, str]:
        """Guarda datasets en formato JSONL."""
        os.makedirs(output_dir, exist_ok=True)
        
        files = {}
        for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            filepath = os.path.join(output_dir, f"{name}.jsonl")
            
            with open(filepath, "w", encoding="utf-8") as f:
                for _, row in df.iterrows():
                    f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
            
            files[name] = filepath
            logger.info(f"Guardado {name}: {len(df)} muestras en {filepath}")
        
        return files

def main():
    """Función principal para ejecutar el preprocesamiento."""
    config = {
        "input_file": "emowoz-dialmage.json",
        "output_dir": "processed_data",
        "random_seed": 42
    }
    
    preprocessor = EmoWOZPreprocessor(config)
    
    # 1. Normalizar datos
    df, stats = preprocessor.normalize_emowoz(config["input_file"])
    
    # 2. División estratificada
    train_df, val_df, test_df = preprocessor.advanced_train_test_split(df)
    
    # 3. Balanceo inteligente del training set
    train_balanced = preprocessor.smart_balance_training_data(train_df)
    
    # 4. Guardar datasets
    files = preprocessor.save_datasets(train_balanced, val_df, test_df, config["output_dir"])
    
    # 5. Guardar estadísticas
    stats_file = os.path.join(config["output_dir"], "preprocessing_stats.json")
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    logger.info("Preprocesamiento completado exitosamente")
    return files

if __name__ == "__main__":
    main()
