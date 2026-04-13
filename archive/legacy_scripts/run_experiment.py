#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de ejecución rápida para experimentos de fricción conversacional.
"""

import sys
import os
from main_pipeline import FrictionDetectionPipeline

def run_quick_experiment():
    """Ejecuta un experimento rápido con configuración por defecto."""
    
    print("🚀 Iniciando experimento de detección de fricción...")
    
    # Verificar archivos necesarios
    required_files = ["emowoz-dialmage.json", "unified_rubrics.json"]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"❌ Archivos faltantes: {missing_files}")
        print("Por favor, asegúrate de tener los archivos de datos en el directorio actual.")
        return
    
    # Crear y ejecutar pipeline
    pipeline = FrictionDetectionPipeline()
    
    try:
        output_dir, results = pipeline.run_full_pipeline()
        
        print("\n" + "="*60)
        print("🎉 EXPERIMENTO COMPLETADO EXITOSAMENTE")
        print("="*60)
        print(f"📁 Resultados guardados en: {output_dir}")
        print(f"🎯 Accuracy general: {results['overall_accuracy']:.3f}")
        
        # Mostrar métricas por clase
        report = results['classification_report']
        print("\n📊 Métricas por clase:")
        for class_id in ['0', '1', '2']:
            if class_id in report:
                class_data = report[class_id]
                friction_type = ['Nula', 'Leve', 'Alta'][int(class_id)]
                print(f"  Clase {class_id} ({friction_type}): F1={class_data['f1-score']:.3f}, Precision={class_data['precision']:.3f}, Recall={class_data['recall']:.3f}")
        
        print(f"\n📄 Ver reporte detallado en: {output_dir}/detailed_report.md")
        
    except Exception as e:
        print(f"❌ Error durante el experimento: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    run_quick_experiment()
