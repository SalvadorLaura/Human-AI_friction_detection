#!/usr/bin/env python3
"""
Dataset Splitter - División estratificada por conversación
Divide el dataset en train/val/test manteniendo integridad conversacional
"""

import pandas as pd
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DatasetSplitter:
    """Splitter para dividir dataset por conversaciones con estratificación"""
    
    def __init__(self, input_file: str = "dataset_final_tfm.jsonl"):
        self.input_file = input_file
        self.train_file = "train_dataset.jsonl"
        self.val_file = "val_dataset.jsonl"
        self.test_file = "test_dataset.jsonl"
        self.random_state = 42
        
        # Proporciones: 70/15/15
        self.train_ratio = 0.70
        self.val_ratio = 0.15
        self.test_ratio = 0.15
    
    def load_jsonl(self, filepath: str) -> pd.DataFrame:
        """Carga archivo JSONL a DataFrame"""
        logger.info(f"Cargando archivo: {filepath}")
        
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        
        df = pd.DataFrame(data)
        logger.info(f"Archivo cargado: {len(df)} filas")
        return df
    
    def get_conversation_labels(self, df: pd.DataFrame) -> Dict[str, int]:
        """Obtiene etiqueta dominante por conversación para estratificación"""
        logger.info("Calculando etiquetas por conversación...")
        
        conversation_labels = {}
        
        for conv_id in df['conversation_id'].unique():
            conv_data = df[df['conversation_id'] == conv_id]
            
            # Filtrar filas con friction_score válido
            valid_scores = conv_data['friction_score'].dropna()
            
            if len(valid_scores) == 0:
                # Si no hay scores válidos, asignar etiqueta 0 (sin fricción)
                conversation_labels[conv_id] = 0
            else:
                # Usar la etiqueta más frecuente en la conversación
                label_counts = Counter(valid_scores)
                dominant_label = label_counts.most_common(1)[0][0]
                conversation_labels[conv_id] = int(dominant_label)
        
        logger.info(f"Etiquetas calculadas para {len(conversation_labels)} conversaciones")
        return conversation_labels
    
    def stratified_conversation_split(self, conversation_labels: Dict[str, int]) -> Tuple[List[str], List[str], List[str]]:
        """Divide conversaciones de forma estratificada"""
        logger.info("Realizando división estratificada...")
        
        conversations = list(conversation_labels.keys())
        labels = [conversation_labels[conv] for conv in conversations]
        
        # Verificar si hay suficientes muestras para estratificación
        from collections import Counter
        label_counts = Counter(labels)
        min_samples = min(label_counts.values())
        
        if min_samples < 2 or len(conversations) < 3:
            logger.warning(f"Muy pocas conversaciones ({len(conversations)}) o clases con pocas muestras (min: {min_samples})")
            logger.warning("Usando división simple sin estratificación")
            
            # División simple sin estratificación
            train_convs, temp_convs = train_test_split(
                conversations,
                test_size=(self.val_ratio + self.test_ratio),
                random_state=self.random_state
            )
            
            if len(temp_convs) >= 2:
                val_size = self.val_ratio / (self.val_ratio + self.test_ratio)
                val_convs, test_convs = train_test_split(
                    temp_convs,
                    test_size=(1 - val_size),
                    random_state=self.random_state
                )
            else:
                # Si hay muy pocas conversaciones, asignar todo a val
                val_convs = temp_convs
                test_convs = []
        else:
            # División estratificada normal
            try:
                # Primera división: train vs (val + test)
                train_convs, temp_convs, train_labels, temp_labels = train_test_split(
                    conversations, labels,
                    test_size=(self.val_ratio + self.test_ratio),
                    stratify=labels,
                    random_state=self.random_state
                )
                
                # Segunda división: val vs test
                val_size = self.val_ratio / (self.val_ratio + self.test_ratio)
                val_convs, test_convs, _, _ = train_test_split(
                    temp_convs, temp_labels,
                    test_size=(1 - val_size),
                    stratify=temp_labels,
                    random_state=self.random_state
                )
            except ValueError as e:
                logger.warning(f"Error en estratificación: {e}")
                logger.warning("Fallback a división simple")
                
                # Fallback a división simple
                train_convs, temp_convs = train_test_split(
                    conversations,
                    test_size=(self.val_ratio + self.test_ratio),
                    random_state=self.random_state
                )
                
                if len(temp_convs) >= 2:
                    val_size = self.val_ratio / (self.val_ratio + self.test_ratio)
                    val_convs, test_convs = train_test_split(
                        temp_convs,
                        test_size=(1 - val_size),
                        random_state=self.random_state
                    )
                else:
                    val_convs = temp_convs
                    test_convs = []
        
        logger.info(f"División completada:")
        logger.info(f"  Train: {len(train_convs)} conversaciones")
        logger.info(f"  Val: {len(val_convs)} conversaciones")
        logger.info(f"  Test: {len(test_convs)} conversaciones")
        
        return train_convs, val_convs, test_convs
    
    def create_splits(self, df: pd.DataFrame, train_convs: List[str], 
                     val_convs: List[str], test_convs: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Crea los DataFrames de cada split"""
        logger.info("Creando splits de datos...")
        
        train_df = df[df['conversation_id'].isin(train_convs)].copy()
        val_df = df[df['conversation_id'].isin(val_convs)].copy()
        test_df = df[df['conversation_id'].isin(test_convs)].copy()
        
        return train_df, val_df, test_df
    
    def audit_splits(self, original_df: pd.DataFrame, train_df: pd.DataFrame, 
                    val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Auditoría de los splits"""
        print("\n" + "="*70)
        print("AUDITORÍA DE SPLITS")
        print("="*70)
        
        # Conteos generales
        total_original = len(original_df)
        total_splits = len(train_df) + len(val_df) + len(test_df)
        
        print(f"Dataset original:     {total_original:,} filas")
        print(f"Train:               {len(train_df):,} filas ({len(train_df)/total_original*100:.1f}%)")
        print(f"Val:                 {len(val_df):,} filas ({len(val_df)/total_original*100:.1f}%)")
        print(f"Test:                {len(test_df):,} filas ({len(test_df)/total_original*100:.1f}%)")
        print(f"Total splits:        {total_splits:,} filas")
        print("-"*70)
        
        # Validación de integridad
        if total_splits == total_original:
            print("✅ INTEGRIDAD: OK - Todas las filas preservadas")
        else:
            print("❌ INTEGRIDAD: ERROR - Filas perdidas o duplicadas")
            print(f"   Diferencia: {total_splits - total_original}")
        
        # Distribución de friction_score por split
        print("\nDISTRIBUCIÓN DE FRICTION_SCORE POR SPLIT")
        print("-"*70)
        
        for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
            valid_scores = df['friction_score'].dropna()
            if len(valid_scores) > 0:
                dist = valid_scores.value_counts().sort_index()
                total_valid = len(valid_scores)
                print(f"{name}:")
                for score, count in dist.items():
                    percentage = (count / total_valid) * 100
                    print(f"  Friction {int(score)}: {count:,} ({percentage:.1f}%)")
            else:
                print(f"{name}: Sin scores válidos")
        
        # Verificar no hay leakage de conversaciones
        train_convs = set(train_df['conversation_id'].unique())
        val_convs = set(val_df['conversation_id'].unique())
        test_convs = set(test_df['conversation_id'].unique())
        
        overlap_train_val = train_convs & val_convs
        overlap_train_test = train_convs & test_convs
        overlap_val_test = val_convs & test_convs
        
        print(f"\nVERIFICACIÓN DE LEAKAGE")
        print("-"*70)
        if not (overlap_train_val or overlap_train_test or overlap_val_test):
            print("✅ NO LEAKAGE: Conversaciones completamente separadas")
        else:
            print("❌ LEAKAGE DETECTADO:")
            if overlap_train_val:
                print(f"  Train-Val: {len(overlap_train_val)} conversaciones")
            if overlap_train_test:
                print(f"  Train-Test: {len(overlap_train_test)} conversaciones")
            if overlap_val_test:
                print(f"  Val-Test: {len(overlap_val_test)} conversaciones")
        
        print("="*70)
    
    def clean_value_for_json(self, v):
        """Limpia un valor para serialización JSON"""
        # Manejar arrays numpy primero
        if isinstance(v, np.ndarray):
            return v.tolist() if v.size > 0 else None
        # Manejar tipos numpy escalares
        elif isinstance(v, (np.integer, np.floating)):
            return v.item()
        # Para valores escalares, verificar si es NA usando try/except
        else:
            try:
                if pd.isna(v):
                    return None
            except (ValueError, TypeError):
                # Si pd.isna() falla, el valor no es NA
                pass
            return v
    
    def save_jsonl(self, df: pd.DataFrame, filepath: str):
        """Guarda DataFrame como JSONL"""
        logger.info(f"Guardando {filepath}...")
        
        with open(filepath, 'w', encoding='utf-8') as f:
            for _, row in df.iterrows():
                # Convertir NaN a null para JSON válido, manejando arrays
                clean_dict = {k: self.clean_value_for_json(v) for k, v in row.to_dict().items()}
                f.write(json.dumps(clean_dict, ensure_ascii=False) + '\n')
        
        logger.info(f"Guardado: {len(df)} filas en {filepath}")
    
    def run_split(self):
        """Ejecuta el proceso completo de división"""
        logger.info("Iniciando división del dataset")
        
        # 1. Cargar dataset
        df = self.load_jsonl(self.input_file)
        
        # 2. Obtener etiquetas por conversación
        conversation_labels = self.get_conversation_labels(df)
        
        # 3. División estratificada
        train_convs, val_convs, test_convs = self.stratified_conversation_split(conversation_labels)
        
        # 4. Crear splits
        train_df, val_df, test_df = self.create_splits(df, train_convs, val_convs, test_convs)
        
        # 5. Auditoría
        self.audit_splits(df, train_df, val_df, test_df)
        
        # 6. Guardar archivos
        self.save_jsonl(train_df, self.train_file)
        self.save_jsonl(val_df, self.val_file)
        self.save_jsonl(test_df, self.test_file)
        
        logger.info("División completada exitosamente")
        return train_df, val_df, test_df

def main():
    """Función principal"""
    splitter = DatasetSplitter()
    train_df, val_df, test_df = splitter.run_split()
    
    print(f"\n🎉 Splits generados:")
    print(f"📊 Train: {splitter.train_file} ({len(train_df):,} filas)")
    print(f"📊 Val: {splitter.val_file} ({len(val_df):,} filas)")
    print(f"📊 Test: {splitter.test_file} ({len(test_df):,} filas)")

if __name__ == "__main__":
    main()
