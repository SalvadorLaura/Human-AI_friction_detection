#!/usr/bin/env python3
"""
Data Factory - Fusión de datasets EmoWOZ y sintético
Preserva esquema completo y realiza auditoría de integridad
"""

import pandas as pd
import json
import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def clean_value_for_json(v):
    # 1. Arrays numpy (siempre primero)
    if isinstance(v, np.ndarray):
        return v.tolist() if v.size > 0 else None

    # 2. Escalares numpy
    if isinstance(v, (np.integer, np.floating)):
        return v.item()

    # 3. None explícito
    if v is None:
        return None

    # 4. NaN pandas (solo escalares)
    if isinstance(v, float) and pd.isna(v):
        return None

    # 5. Todo lo demás
    return v


class DataFactory:
    """Factory para fusionar datasets con auditoría completa"""
    
    def __init__(self):
        self.emowoz_file = "2512056 emo_woz_normalized_v3 (1).jsonl"
        self.synthetic_file = "260208_synthetic_norm_conv.jsonl"
        self.output_file = "dataset_final_tfm.jsonl"
        
    def load_jsonl(self, filepath: str) -> pd.DataFrame:
        """Carga archivo JSONL a DataFrame"""
        logger.info(f"Cargando archivo: {filepath}")
        
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        
        df = pd.DataFrame(data)
        logger.info(f"Archivo cargado: {len(df)} filas, {len(df.columns)} columnas")
        return df
    
    def harmonize_schemas(self, emowoz_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> pd.DataFrame:
        """Armoniza esquemas - preserva todas las columnas de EmoWOZ"""
        logger.info("Armonizando esquemas...")
        
        # Obtener todas las columnas de EmoWOZ (esquema de referencia)
        emowoz_columns = set(emowoz_df.columns)
        synthetic_columns = set(synthetic_df.columns)
        
        # Columnas faltantes en sintético
        missing_in_synthetic = emowoz_columns - synthetic_columns
        
        if missing_in_synthetic:
            logger.info(f"Columnas faltantes en sintético: {missing_in_synthetic}")
            for col in missing_in_synthetic:
                synthetic_df[col] = None
        
        # Reordenar columnas del sintético para que coincidan con EmoWOZ
        synthetic_df = synthetic_df[emowoz_df.columns]
        
        logger.info(f"Esquemas armonizados: {len(emowoz_df.columns)} columnas")
        return synthetic_df
    
    def audit_counts(self, emowoz_df: pd.DataFrame, synthetic_df: pd.DataFrame, final_df: pd.DataFrame):
        """Auditoría de conteos antes y después del merge"""
        N = len(emowoz_df)
        M = len(synthetic_df)
        T = len(final_df)
        
        print("\n" + "="*60)
        print("AUDITORÍA DE CONTEOS")
        print("="*60)
        print(f"EmoWOZ (N):           {N:,}")
        print(f"Sintético (M):        {M:,}")
        print(f"Total esperado (N+M): {N+M:,}")
        print(f"Total obtenido (T):   {T:,}")
        print("-"*60)
        
        if T == N + M:
            print("✅ VALIDACIÓN: OK - Los conteos coinciden")
        else:
            print("❌ VALIDACIÓN: ERROR - Discrepancia en conteos")
            print(f"   Diferencia: {T - (N + M)}")
        
        print("="*60)
    
    def show_friction_distribution(self, df: pd.DataFrame):
        """Muestra distribución de friction_score"""
        print("\nDISTRIBUCIÓN DE FRICTION_SCORE")
        print("-"*40)
        
        if 'friction_score' in df.columns:
            dist = df['friction_score'].value_counts().sort_index()
            total = len(df)
            
            for score, count in dist.items():
                percentage = (count / total) * 100
                print(f"Friction {score}: {count:,} ({percentage:.2f}%)")
        else:
            print("⚠️  Columna 'friction_score' no encontrada")
        print("-"*40)
    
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
    
    def show_sample_rows(self, df: pd.DataFrame, n_rows: int = 2):
        """Muestra las primeras n filas en formato JSON"""
        print(f"\nPRIMERAS {n_rows} FILAS DEL RESULTADO FINAL")
        print("-"*60)
        
        for i in range(min(n_rows, len(df))):
            row_dict = df.iloc[i].to_dict()
            # Convertir NaN a null para JSON válido, manejando arrays
            clean_dict = {k: self.clean_value_for_json(v) for k, v in row_dict.items()}
            print(f"Fila {i+1}:")
            print(json.dumps(clean_dict, ensure_ascii=False, indent=2))
            print("-"*60)
    
    def save_jsonl(self, df: pd.DataFrame, filepath: str):
        """Guarda DataFrame como JSONL"""
        logger.info(f"Guardando resultado en: {filepath}")
        
        with open(filepath, 'w', encoding='utf-8') as f:
            for _, row in df.iterrows():
                # Convertir NaN a null para JSON válido, manejando arrays
                clean_dict = {k: self.clean_value_for_json(v) for k, v in row.to_dict().items()}
                f.write(json.dumps(clean_dict, ensure_ascii=False) + '\n')
        
        logger.info(f"Archivo guardado exitosamente: {len(df)} filas")
    
    def run_fusion(self):
        """Ejecuta el proceso completo de fusión"""
        logger.info("Iniciando proceso de fusión de datasets")
        
        # 1. Cargar archivos
        emowoz_df = self.load_jsonl(self.emowoz_file)
        synthetic_df = self.load_jsonl(self.synthetic_file)
        
        # 2. Armonizar esquemas
        synthetic_df = self.harmonize_schemas(emowoz_df, synthetic_df)
        
        # 3. Fusionar datasets
        logger.info("Fusionando datasets...")
        combined_df = pd.concat([emowoz_df, synthetic_df], ignore_index=True)
        
        # 4. Shuffle reproducible
        logger.info("Aplicando shuffle reproducible (random_state=42)...")
        final_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # 5. Auditoría de conteos
        self.audit_counts(emowoz_df, synthetic_df, final_df)
        
        # 6. Mostrar distribución de friction_score
        self.show_friction_distribution(final_df)
        
        # 7. Mostrar filas de muestra
        self.show_sample_rows(final_df)
        
        # 8. Guardar resultado
        self.save_jsonl(final_df, self.output_file)
        
        logger.info("Proceso de fusión completado exitosamente")
        return final_df

def main():
    """Función principal"""
    factory = DataFactory()
    result_df = factory.run_fusion()
    print(f"\n🎉 Dataset final generado: {factory.output_file}")
    print(f"📊 Total de filas: {len(result_df):,}")

if __name__ == "__main__":
    main()
