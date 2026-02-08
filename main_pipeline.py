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
from friction_model import ImprovedCrossEncoder, ModelConfig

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
                "use_class_weights": True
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
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        logger.info("Preprocesamiento completado")
        return files
    
    def run_training(self, data_files: dict) -> str:
        """Ejecuta el entrenamiento del modelo."""
        logger.info("=== FASE 2: ENTRENAMIENTO ===")
        
        # Configurar modelo
        model_config = ModelConfig(**self.config["model"])
        model = ImprovedCrossEncoder(model_config)
        
        # Cargar rúbricas
        model.load_rubrics(self.config["data"]["rubrics_file"])
        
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
        
        # Preparar datasets
        train_dataset = model.prepare_training_data(train_df)
        val_dataset = model.prepare_training_data(val_df) if len(val_df) > 0 else None
        
        # Entrenar
        model_dir = os.path.join(self.output_dir, "model")
        trainer = model.train(train_dataset, val_dataset, model_dir)
        
        # Guardar configuración del modelo
        config_file = os.path.join(model_dir, "model_config.json")
        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(self.config["model"], f, indent=2)
        
        logger.info("Entrenamiento completado")
        return model_dir
    
    def run_evaluation(self, model_dir: str, data_files: dict) -> dict:
        """Ejecuta la evaluación del modelo."""
        logger.info("=== FASE 3: EVALUACIÓN ===")
        
        # Cargar modelo entrenado
        model_config = ModelConfig(**self.config["model"])
        model = ImprovedCrossEncoder(model_config)
        model.load_rubrics(self.config["data"]["rubrics_file"])
        
        # Cargar modelo desde disco
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        
        # Evaluar en test set
        import pandas as pd
        test_df = pd.read_json(data_files["test"], lines=True)
        
        # LEAKAGE PREVENTION: Verificar campos seguros en test
        required_fields = ['text', 'friction_score']
        missing_fields = [f for f in required_fields if f not in test_df.columns]
        if missing_fields:
            raise ValueError(f"Campos requeridos faltantes en test: {missing_fields}")
        
        logger.info("LEAKAGE PREVENTION: Test dataset usando solo campos seguros (text, friction_score)")
        results = model.evaluate_model(test_df)
        
        # Guardar resultados
        results_file = os.path.join(self.output_dir, "evaluation_results.json")
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Crear reporte detallado
        self.create_detailed_report(results, test_df)
        
        logger.info("Evaluación completada")
        return results
    
    def create_detailed_report(self, results: dict, test_df):
        """Crea un reporte detallado de la evaluación."""
        report_file = os.path.join(self.output_dir, "detailed_report.md")
        
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(f"# Reporte de Evaluación - Experimento {self.timestamp}\n\n")
            
            f.write("## Configuración del Experimento\n")
            f.write(f"```json\n{json.dumps(self.config, indent=2)}\n```\n\n")
            
            f.write("## Métricas Generales\n")
            f.write(f"- **Accuracy General**: {results['overall_accuracy']:.3f}\n")
            
            report = results['classification_report']
            f.write(f"- **F1-Score Macro**: {report['macro avg']['f1-score']:.3f}\n")
            f.write(f"- **F1-Score Weighted**: {report['weighted avg']['f1-score']:.3f}\n\n")
            
            f.write("## Métricas por Clase\n")
            for class_id in ['0', '1', '2']:
                if class_id in report:
                    class_data = report[class_id]
                    f.write(f"### Clase {class_id} (Fricción {'Nula' if class_id=='0' else 'Leve' if class_id=='1' else 'Alta'})\n")
                    f.write(f"- Precision: {class_data['precision']:.3f}\n")
                    f.write(f"- Recall: {class_data['recall']:.3f}\n")
                    f.write(f"- F1-Score: {class_data['f1-score']:.3f}\n")
                    f.write(f"- Support: {class_data['support']}\n\n")
            
            f.write("## Matriz de Confusión\n")
            cm = results['confusion_matrix']
            f.write("```\n")
            f.write("Predicho →  0    1    2\n")
            f.write("Real ↓\n")
            for i, row in enumerate(cm):
                f.write(f"  {i}      {row[0]:4d} {row[1]:4d} {row[2]:4d}\n")
            f.write("```\n\n")
            
            f.write("## Análisis de Errores\n")
            # Análisis de casos mal clasificados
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
