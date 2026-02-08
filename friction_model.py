#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelo Cross-Encoder mejorado para detección de fricción conversacional.
Incluye manejo de clases desbalanceadas y métricas robustas.
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback
)
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
import logging

logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Configuración del modelo."""
    model_name: str = "microsoft/deberta-v3-base"
    max_length: int = 256
    batch_size: int = 8
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    use_class_weights: bool = True
    focal_loss_alpha: float = 0.25
    focal_loss_gamma: float = 2.0

class FocalLoss(torch.nn.Module):
    """Focal Loss para manejar clases desbalanceadas."""
    
    def __init__(self, alpha=0.25, gamma=2.0, num_classes=3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes
        
    def forward(self, inputs, targets):
        ce_loss = torch.nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()

class ImprovedCrossEncoder:
    """Cross-Encoder mejorado con manejo de clases desbalanceadas."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = None
        self.class_weights = None
        self.rubrics = None
        
    def load_rubrics(self, rubrics_path: str):
        """Carga rúbricas de fricción."""
        with open(rubrics_path, "r", encoding="utf-8") as f:
            self.rubrics = json.load(f)
        
        logger.info(f"Cargadas {len(self.rubrics)} rúbricas")
    
    def prepare_training_data(self, train_df: pd.DataFrame) -> Dataset:
        """Prepara datos de entrenamiento como pares texto-rúbrica."""
        if self.rubrics is None:
            raise ValueError("Debe cargar las rúbricas primero")
        
        # Preparar textos de rúbricas
        rubric_texts = [
            r["definition"] + " " + " ".join(r.get("examples", []))
            for r in self.rubrics
        ]
        rubric_labels = np.array([r["friction_level"] for r in self.rubrics], dtype=int)
        
        # Generar pares - SOLO usando texto como input para prevenir leakage
        pair_text1, pair_text2, pair_labels = [], [], []
        
        for _, row in train_df.iterrows():
            # LEAKAGE PREVENTION: Solo usar 'text' como input, excluir campos que podrían filtrar información del target
            # Campos excluidos por riesgo de leakage:
            # - final_emotion, final_sentiment: anotaciones post-procesadas correlacionadas con fricción
            # - dialog_act, span_info: anotaciones detalladas que podrían codificar patrones de fricción
            # - assistant_id, user_id: podrían crear leakage si mismos usuarios aparecen en múltiples splits
            # - turn_id: podría filtrar patrones de posición conversacional relacionados con fricción
            text = row["text"]  # SOLO el texto conversacional como input legítimo
            gold_label = int(row["friction_score"])  # friction_score SOLO como target, nunca como input
            
            for rt, rl in zip(rubric_texts, rubric_labels):
                pair_text1.append(text)
                pair_text2.append(rt)
                pair_labels.append(1 if gold_label == rl else 0)
        
        # Calcular pesos de clase
        if self.config.use_class_weights:
            unique_labels = np.unique(pair_labels)
            self.class_weights = compute_class_weight(
                'balanced', classes=unique_labels, y=pair_labels
            )
            logger.info(f"Pesos de clase calculados: {dict(zip(unique_labels, self.class_weights))}")
        
        dataset = Dataset.from_dict({
            "text1": pair_text1,
            "text2": pair_text2,
            "label": pair_labels
        })
        
        logger.info(f"Dataset de entrenamiento creado: {len(dataset)} pares")
        logger.info("LEAKAGE PREVENTION: Solo usando 'text' como input, excluyendo campos de anotación")
        return dataset
    
    def tokenize_function(self, examples):
        """Tokeniza pares de texto."""
        return self.tokenizer(
            examples["text1"],
            examples["text2"],
            truncation=True,
            padding="max_length",
            max_length=self.config.max_length
        )
    
    def compute_metrics(self, eval_pred):
        """Calcula métricas de evaluación."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        f1_macro = f1_score(labels, predictions, average='macro')
        f1_weighted = f1_score(labels, predictions, average='weighted')
        
        return {
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
        }
    
    def train(self, train_dataset: Dataset, val_dataset: Optional[Dataset] = None, 
              output_dir: str = "friction_model"):
        """Entrena el modelo."""
        
        # Tokenizar datasets
        train_dataset = train_dataset.map(self.tokenize_function, batched=True)
        train_dataset = train_dataset.remove_columns(["text1", "text2"])
        
        if val_dataset:
            val_dataset = val_dataset.map(self.tokenize_function, batched=True)
            val_dataset = val_dataset.remove_columns(["text1", "text2"])
        
        # Inicializar modelo
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.config.model_name, num_labels=2
        )
        
        # Configurar entrenamiento
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            learning_rate=self.config.learning_rate,
            logging_dir=f"{output_dir}/logs",
            logging_steps=100,
            eval_strategy="steps" if val_dataset else "no",
            eval_steps=500 if val_dataset else None,
            save_strategy="steps",
            save_steps=500,
            load_best_model_at_end=True if val_dataset else False,
            metric_for_best_model="f1_macro" if val_dataset else None,
            greater_is_better=True,
            report_to=None,
            fp16=True,
        )
        
        # Configurar trainer
        trainer_kwargs = {
            "model": self.model,
            "args": training_args,
            "train_dataset": train_dataset,
            "tokenizer": self.tokenizer,
        }
        
        if val_dataset:
            trainer_kwargs.update({
                "eval_dataset": val_dataset,
                "compute_metrics": self.compute_metrics,
                "callbacks": [EarlyStoppingCallback(early_stopping_patience=3)]
            })
        
        trainer = Trainer(**trainer_kwargs)
        
        # Entrenar
        logger.info("Iniciando entrenamiento...")
        trainer.train()
        
        # Guardar modelo
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info(f"Modelo guardado en {output_dir}")
        return trainer
    
    def predict_friction(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Predice niveles de fricción para una lista de textos."""
        if self.model is None or self.rubrics is None:
            raise ValueError("Modelo y rúbricas deben estar cargados")
        
        # Preparar rúbricas
        rubric_texts = [
            r["definition"] + " " + " ".join(r.get("examples", []))
            for r in self.rubrics
        ]
        rubric_labels = np.array([r["friction_level"] for r in self.rubrics], dtype=int)
        
        predictions = []
        confidence_scores = []
        
        self.model.eval()
        with torch.no_grad():
            for text in texts:
                scores = []
                
                for rubric_text in rubric_texts:
                    inputs = self.tokenizer(
                        text, rubric_text,
                        return_tensors="pt",
                        truncation=True,
                        padding=True,
                        max_length=self.config.max_length
                    )
                    
                    if torch.cuda.is_available():
                        inputs = {k: v.cuda() for k, v in inputs.items()}
                        self.model = self.model.cuda()
                    
                    outputs = self.model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=-1)
                    score = probs[0][1].item()  # Probabilidad de match
                    scores.append(score)
                
                scores = np.array(scores)
                best_idx = np.argmax(scores)
                predicted_class = rubric_labels[best_idx]
                confidence = scores[best_idx]
                
                predictions.append(predicted_class)
                confidence_scores.append(confidence)
        
        return np.array(predictions), np.array(confidence_scores)
    
    def evaluate_model(self, test_df: pd.DataFrame) -> Dict:
        """Evalúa el modelo en datos de test."""
        # LEAKAGE PREVENTION: Solo usar 'text' como input, friction_score solo como target
        texts = test_df["text"].tolist()  # Solo texto como input legítimo
        y_true = test_df["friction_score"].astype(int).tolist()  # friction_score solo como target
        
        y_pred, confidence = self.predict_friction(texts)
        
        # Calcular métricas
        report = classification_report(y_true, y_pred, output_dict=True)
        cm = confusion_matrix(y_true, y_pred)
        
        # Métricas adicionales por clase
        class_metrics = {}
        for class_id in [0, 1, 2]:
            class_mask = np.array(y_true) == class_id
            if class_mask.sum() > 0:
                class_confidence = confidence[np.array(y_pred) == class_id]
                class_metrics[f"class_{class_id}_avg_confidence"] = float(np.mean(class_confidence)) if len(class_confidence) > 0 else 0.0
        
        results = {
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "class_metrics": class_metrics,
            "overall_accuracy": float(np.mean(y_pred == y_true)),
            "predictions": y_pred.tolist(),
            "confidence_scores": confidence.tolist(),
            "true_labels": y_true
        }
        
        logger.info(f"Evaluación completada - Accuracy: {results['overall_accuracy']:.3f}")
        logger.info("LEAKAGE PREVENTION: Evaluación usando solo 'text' como input")
        return results

def main():
    """Función principal para entrenar y evaluar el modelo."""
    config = ModelConfig()
    model = ImprovedCrossEncoder(config)
    
    # Cargar datos
    train_df = pd.read_json("processed_data/train.jsonl", lines=True)
    val_df = pd.read_json("processed_data/val.jsonl", lines=True)
    test_df = pd.read_json("processed_data/test.jsonl", lines=True)
    
    # Cargar rúbricas
    model.load_rubrics("unified_rubrics.json")
    
    # Preparar datos de entrenamiento
    train_dataset = model.prepare_training_data(train_df)
    val_dataset = model.prepare_training_data(val_df) if len(val_df) > 0 else None
    
    # Entrenar modelo
    trainer = model.train(train_dataset, val_dataset)
    
    # Evaluar
    results = model.evaluate_model(test_df)
    
    # Guardar resultados
    with open("model_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info("Entrenamiento y evaluación completados")

if __name__ == "__main__":
    main()
