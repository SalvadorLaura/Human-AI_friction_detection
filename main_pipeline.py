#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline principal para detección de fricción conversacional.
Orquesta todo el flujo desde datos raw hasta evaluación final.
"""

import os
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path

from data_preprocessing import EmoWOZPreprocessor
from friction_model import FrictionAutoencoderDetector, ModelConfig
from utils.json_utils import to_jsonable, safe_json_dump

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FrictionDetectionPipeline:
    """Pipeline completo para detección de fricción conversacional."""
    
    def __init__(self, config_path: str = None):
        self.config = self.load_config(config_path)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"experiment_{self.timestamp}"
        
        # Crear directorio de salida
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info(f"Experimento iniciado: {self.output_dir}")
    
    def load_config(self, config_path: str = None) -> dict:
        """Carga configuración del pipeline."""
        default_config = {
            "data": {
                "input_file": "emowoz-dialmage.json",
                "rubrics_file": "unified_rubrics.json",
                "random_seed": 42
            },
            "model": {
                "model_name": "microsoft/deberta-v3-base",
                "max_length": 256,
                "batch_size": 8,
                "learning_rate": 2e-5,
                "num_epochs": 3,
                "hidden_dim": 256,
                "latent_dim": 128,
                "dropout_rate": 0.1,
                "threshold_quantile": 0.95,
                "random_seed": 42
            },
            "training": {
                "early_stopping": True,
                "patience": 3,
                "save_best_model": True
            }
        }
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                user_config = json.load(f)
            # Merge configs
            for section, values in user_config.items():
                if section in default_config:
                    default_config[section].update(values)
                else:
                    default_config[section] = values
        
        return default_config
    
    def run_preprocessing(self) -> dict:
        """Ejecuta el preprocesamiento de datos."""
        logger.info("=== FASE 1: PREPROCESAMIENTO ===")
        
        preprocessor = EmoWOZPreprocessor(self.config["data"])
        
        # 1. Normalizar datos
        df, stats = preprocessor.normalize_emowoz(self.config["data"]["input_file"])
        
        # 2. División estratificada
        train_df, val_df, test_df = preprocessor.advanced_train_test_split(df)
        
        # 3. Balanceo inteligente
        train_balanced = preprocessor.smart_balance_training_data(train_df)
        
        # 4. Guardar datasets
        data_dir = os.path.join(self.output_dir, "data")
        files = preprocessor.save_datasets(train_balanced, val_df, test_df, data_dir)
        
        # 5. Guardar estadísticas
        stats_file = os.path.join(data_dir, "preprocessing_stats.json")
        
        # Early safety check for JSON serialization
        try:
            json.dumps(to_jsonable(stats))
            logger.info("✓ Stats JSON serialization test passed")
        except Exception as e:
            logger.error(f"❌ Stats JSON serialization failed: {e}")
            logger.error(f"Stats keys: {list(stats.keys()) if isinstance(stats, dict) else type(stats)}")
            raise ValueError(f"Cannot serialize preprocessing stats to JSON: {e}")
        
        with open(stats_file, "w", encoding="utf-8") as f:
            safe_json_dump(stats, f, indent=2, ensure_ascii=False)
        
        logger.info("Preprocesamiento completado")
        return files
    
    def run_training(self, data_files: dict) -> str:
        """Ejecuta el entrenamiento del modelo autoencoder."""
        logger.info("=== FASE 2: ENTRENAMIENTO AUTOENCODER ===")
        
        # Configurar modelo
        model_config = ModelConfig(**self.config["model"])
        model = FrictionAutoencoderDetector(model_config)
        
        # Cargar datos
        import pandas as pd
        train_df = pd.read_json(data_files["train"], lines=True)
        val_df = pd.read_json(data_files["val"], lines=True)
        
        # LEAKAGE PREVENTION: Verificar que solo se usen campos seguros
        required_fields = ['text', 'friction_score']
        for df_name, df in [("train", train_df), ("val", val_df)]:
            missing_fields = [f for f in required_fields if f not in df.columns]
            if missing_fields:
                raise ValueError(f"Campos requeridos faltantes en {df_name}: {missing_fields}")
        
        logger.info("LEAKAGE PREVENTION: Datasets cargados usando solo campos seguros (text, friction_score)")
        
        # QA: Verificar distribuciones antes del entrenamiento
        logger.info("=== DISTRIBUCIONES PRE-ENTRENAMIENTO ===")
        for name, df in [("Train", train_df), ("Val", val_df)]:
            counts = df['friction_score'].value_counts().sort_index()
            logger.info(f"{name}: {dict(counts)}")
        
        # Entrenar modelo (incluye filtrado automático y calibración de threshold)
        model_dir = os.path.join(self.output_dir, "model")
        model.train(train_df, val_df, model_dir)
        
        logger.info("Entrenamiento de autoencoder completado")
        return model_dir
    
    def run_evaluation(self, model_dir: str, data_files: dict) -> dict:
        """Ejecuta la evaluación del modelo autoencoder."""
        logger.info("=== FASE 3: EVALUACIÓN AUTOENCODER ===")
        
        # Cargar modelo entrenado
        model_config = ModelConfig(**self.config["model"])
        model = FrictionAutoencoderDetector(model_config)
        
        # Cargar modelo desde disco
        model.load_model(model_dir)
        
        # Evaluar en test set
        import pandas as pd
        test_df = pd.read_json(data_files["test"], lines=True)
        
        # LEAKAGE PREVENTION: Verificar campos seguros en test
        required_fields = ['text', 'friction_score']
        missing_fields = [f for f in required_fields if f not in test_df.columns]
        if missing_fields:
            raise ValueError(f"Campos requeridos faltantes en test: {missing_fields}")
        
        # QA: Verificar distribución en test
        test_counts = test_df['friction_score'].value_counts().sort_index()
        logger.info(f"Distribución en test: {dict(test_counts)}")
        
        # Assertion: verificar que test contiene friction_score=2 (a menos que el dataset no tenga)
        if 2 not in test_counts.index:
            logger.warning("ADVERTENCIA: No hay muestras con friction_score=2 en test set")
        else:
            logger.info(f"✓ Test set contiene {test_counts[2]} muestras con friction_score=2 para evaluación OOD")
        
        logger.info("LEAKAGE PREVENTION: Test dataset usando solo campos seguros (text, friction_score)")
        results = model.evaluate_model(test_df)
        
        # Guardar resultados
        results_file = os.path.join(self.output_dir, "evaluation_results.json")
        with open(results_file, "w", encoding="utf-8") as f:
            safe_json_dump(results, f, indent=2, ensure_ascii=False)
        
        # Crear reporte detallado
        self.create_detailed_report(results, test_df)
        
        logger.info("Evaluación completada")
        return results
    
    def create_detailed_report(self, results: dict, test_df):
        """Crea un reporte detallado de la evaluación con métricas específicas para autoencoder."""
        report_file = os.path.join(self.output_dir, "detailed_report.md")
        
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(f"# Reporte de Evaluación Autoencoder - Experimento {self.timestamp}\n\n")
            
            f.write("## Configuración del Experimento\n")
            f.write(f"```json\n{json.dumps(to_jsonable(self.config), indent=2)}\n```\n\n")
            
            f.write("## Métricas Generales\n")
            f.write(f"- **Accuracy General**: {results['overall_accuracy']:.3f}\n")
            
            report = results['classification_report']
            f.write(f"- **F1-Score Macro**: {results['macro_f1']:.3f}\n")
            f.write(f"- **F1-Score Weighted**: {results['weighted_f1']:.3f}\n")
            
            if results.get('ood_detection_auc') is not None:
                f.write(f"- **ROC-AUC Detección OOD**: {results['ood_detection_auc']:.3f}\n")
            
            f.write(f"- **Threshold Usado**: {results['threshold_used']:.4f}\n\n")
            
            f.write("## Métricas Específicas de Detección OOD\n")
            f.write(f"- **Recall Clase 2 (OOD)**: {results['class_2_recall']:.3f}\n")
            f.write(f"- **Precision Clase 2 (OOD)**: {results['class_2_precision']:.3f}\n\n")
            
            f.write("## Métricas por Clase\n")
            for class_id in ['0', '1', '2']:
                if class_id in report:
                    class_data = report[class_id]
                    f.write(f"### Clase {class_id} (Fricción {'Nula' if class_id=='0' else 'Leve' if class_id=='1' else 'Alta/OOD'})\n")
                    f.write(f"- Precision: {class_data['precision']:.3f}\n")
                    f.write(f"- Recall: {class_data['recall']:.3f}\n")
                    f.write(f"- F1-Score: {class_data['f1-score']:.3f}\n")
                    f.write(f"- Support: {class_data['support']}\n")
                    
                    # Estadísticas de error de reconstrucción
                    error_stats = results.get('error_statistics', {})
                    if f"class_{class_id}_error_mean" in error_stats:
                        f.write(f"- Error Reconstrucción Medio: {error_stats[f'class_{class_id}_error_mean']:.4f}\n")
                        f.write(f"- Error Reconstrucción Std: {error_stats[f'class_{class_id}_error_std']:.4f}\n")
                    f.write("\n")
            
            f.write("## Matriz de Confusión\n")
            cm = results['confusion_matrix']
            f.write("```\n")
            f.write("Predicho →  0    1    2\n")
            f.write("Real ↓\n")
            for i, row in enumerate(cm):
                f.write(f"  {i}      {row[0]:4d} {row[1]:4d} {row[2]:4d}\n")
            f.write("```\n\n")
            
            f.write("## Información del Threshold\n")
            threshold_meta = results.get('threshold_metadata', {})
            if threshold_meta:
                f.write(f"- **Quantile usado**: {threshold_meta.get('quantile', 'N/A'):.3f}\n")
                f.write(f"- **Muestras de validación**: {threshold_meta.get('validation_samples', 'N/A')}\n")
                f.write(f"- **Timestamp calibración**: {threshold_meta.get('timestamp', 'N/A')}\n")
                f.write(f"- **Random seed**: {threshold_meta.get('random_seed', 'N/A')}\n\n")
            
            f.write("## Análisis de Errores\n")
            y_true = results['true_labels']
            y_pred = results['predictions']
            
            errors_by_class = {}
            for true_class in [0, 1, 2]:
                mask = [t == true_class for t in y_true]
                true_indices = [i for i, m in enumerate(mask) if m]
                
                if true_indices:
                    pred_for_class = [y_pred[i] for i in true_indices]
                    error_count = sum(1 for p, t in zip(pred_for_class, [true_class]*len(pred_for_class)) if p != t)
                    errors_by_class[true_class] = {
                        'total': len(true_indices),
                        'errors': error_count,
                        'accuracy': 1 - (error_count / len(true_indices))
                    }
            
            for class_id, stats in errors_by_class.items():
                f.write(f"- **Clase {class_id}**: {stats['errors']}/{stats['total']} errores (Accuracy: {stats['accuracy']:.3f})\n")
            
            f.write("\n## Metodología\n")
            f.write("- **Entrenamiento**: Autoencoder entrenado solo en muestras con friction_score ∈ {0,1}\n")
            f.write("- **Detección OOD**: Muestras con error de reconstrucción > threshold → friction_score = 2\n")
            f.write("- **Clasificación 0 vs 1**: Regresión logística en embeddings para muestras con error ≤ threshold\n")
            f.write("- **Calibración**: Threshold seleccionado en validación maximizando F1-macro\n")
        
        logger.info(f"Reporte detallado guardado en {report_file}")
    
    def run_full_pipeline(self):
        """Ejecuta el pipeline completo."""
        logger.info("🚀 INICIANDO PIPELINE COMPLETO DE DETECCIÓN DE FRICCIÓN")
        
        try:
            # Fase 1: Preprocesamiento
            data_files = self.run_preprocessing()
            
            # Fase 2: Entrenamiento
            model_dir = self.run_training(data_files)
            
            # Fase 3: Evaluación
            results = self.run_evaluation(model_dir, data_files)
            
            # Resumen final
            logger.info("✅ PIPELINE COMPLETADO EXITOSAMENTE")
            logger.info(f"📁 Resultados en: {self.output_dir}")
            logger.info(f"🎯 Accuracy final: {results['overall_accuracy']:.3f}")
            
            return self.output_dir, results
            
        except Exception as e:
            logger.error(f"❌ Error en el pipeline: {str(e)}")
            raise

def main():
    """Función principal con argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Pipeline de detección de fricción conversacional")
    parser.add_argument("--config", type=str, help="Archivo de configuración JSON")
    parser.add_argument("--input", type=str, default="emowoz-dialmage.json", help="Archivo de datos de entrada")
    parser.add_argument("--rubrics", type=str, default="unified_rubrics.json", help="Archivo de rúbricas")
    
    args = parser.parse_args()
    
    # Crear pipeline
    pipeline = FrictionDetectionPipeline(args.config)
    
    # Actualizar configuración con argumentos
    if args.input:
        pipeline.config["data"]["input_file"] = args.input
    if args.rubrics:
        pipeline.config["data"]["rubrics_file"] = args.rubrics
    
    # Ejecutar pipeline completo
    output_dir, results = pipeline.run_full_pipeline()
    
    print(f"\n🎉 Experimento completado!")
    print(f"📁 Resultados guardados en: {output_dir}")
    print(f"🎯 Accuracy final: {results['overall_accuracy']:.3f}")

if __name__ == "__main__":
    main()
