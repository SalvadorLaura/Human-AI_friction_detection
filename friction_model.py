#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelo Cross-Encoder mejorado para detección de fricción conversacional.
Incluye manejo de clases desbalanceadas y métricas robustas.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from transformers import (
    AutoTokenizer, AutoModel,
    Trainer, TrainingArguments, EarlyStoppingCallback
)
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import logging

# Import JSON utils with fallback
try:
    from utils.json_utils import to_jsonable, safe_json_dump
except ImportError:
    # Fallback implementation if utils not available
    def to_jsonable(obj):
        if hasattr(obj, 'item'):  # numpy/pandas scalars
            return obj.item()
        elif hasattr(obj, 'tolist'):  # numpy arrays
            return obj.tolist()
        return obj
    
    def safe_json_dump(obj, fp, **kwargs):
        json.dump(to_jsonable(obj), fp, **kwargs)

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
    # Autoencoder specific configs
    hidden_dim: int = 256
    latent_dim: int = 128
    dropout_rate: float = 0.1
    # OOD detection configs
    threshold_quantile: float = 0.95
    threshold_search_range: List[float] = None
    random_seed: int = 42
    
    def __post_init__(self):
        if self.threshold_search_range is None:
            self.threshold_search_range = [0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]

class TextAutoencoder(nn.Module):
    """Autoencoder para detección de anomalías en texto."""
    
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, dropout_rate: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, input_dim)
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded
    
    def get_reconstruction_error(self, x):
        """Calcula el error de reconstrucción."""
        with torch.no_grad():
            reconstructed, _ = self.forward(x)
            error = torch.mean((x - reconstructed) ** 2, dim=1)
            return error.cpu().numpy()

class FrictionAutoencoderDetector:
    """Detector de fricción basado en autoencoder con detección OOD."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.text_encoder = None  # Transformer para embeddings
        self.autoencoder = None   # Autoencoder para detección OOD
        self.classifier_01 = None # Clasificador binario para 0 vs 1
        self.scaler = StandardScaler()
        self.threshold = None
        self.threshold_metadata = {}
        
        # Set random seeds for reproducibility
        torch.manual_seed(config.random_seed)
        np.random.seed(config.random_seed)
    
    def filter_training_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filtra datos de entrenamiento para excluir friction_score=2."""
        original_count = len(df)
        
        # Determinar si friction_score es por turno o por conversación
        # Basado en el código existente, parece ser por turno
        filtered_df = df[df['friction_score'] != 2].copy()
        filtered_count = len(filtered_df)
        
        logger.info(f"FILTRADO DE ENTRENAMIENTO:")
        logger.info(f"  Original: {original_count} muestras")
        logger.info(f"  Filtrado: {filtered_count} muestras (excluidas {original_count - filtered_count} con friction_score=2)")
        
        # Verificar distribución después del filtrado
        friction_counts = filtered_df['friction_score'].value_counts().sort_index()
        logger.info(f"  Distribución post-filtrado: {dict(friction_counts)}")
        
        # Assertion: no debe haber friction_score=2 en entrenamiento
        assert 2 not in filtered_df['friction_score'].values, "ERROR: friction_score=2 encontrado en datos de entrenamiento filtrados"
        
        return filtered_df
    
    def get_text_embeddings(self, texts: List[str]) -> np.ndarray:
        """Obtiene embeddings de texto usando el modelo transformer."""
        if self.text_encoder is None:
            self.text_encoder = AutoModel.from_pretrained(self.config.model_name)
            if torch.cuda.is_available():
                self.text_encoder = self.text_encoder.cuda()
        
        embeddings = []
        self.text_encoder.eval()
        
        with torch.no_grad():
            for i in range(0, len(texts), self.config.batch_size):
                batch_texts = texts[i:i + self.config.batch_size]
                
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=self.config.max_length
                )
                
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                outputs = self.text_encoder(**inputs)
                # Usar [CLS] token embedding
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def prepare_training_data(self, train_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepara datos de entrenamiento para autoencoder (solo friction_score 0,1)."""
        
        # PASO 1: Filtrar datos de entrenamiento (excluir friction_score=2)
        filtered_df = self.filter_training_data(train_df)
        
        # PASO 2: Extraer textos y labels
        texts = filtered_df["text"].tolist()  # LEAKAGE PREVENTION: Solo texto como input
        labels = filtered_df["friction_score"].astype(int).tolist()  # Solo como target
        
        # PASO 3: Obtener embeddings
        logger.info("Generando embeddings de texto...")
        embeddings = self.get_text_embeddings(texts)
        
        # PASO 4: Normalizar embeddings
        embeddings_scaled = self.scaler.fit_transform(embeddings)
        
        logger.info(f"Datos de entrenamiento preparados: {len(embeddings_scaled)} muestras")
        logger.info("LEAKAGE PREVENTION: Solo usando 'text' como input, friction_score solo como target")
        
        return embeddings_scaled, np.array(labels)
    
    def train_autoencoder(self, embeddings: np.ndarray, val_embeddings: np.ndarray = None) -> None:
        """Entrena el autoencoder en embeddings de friction_score 0,1."""
        
        input_dim = embeddings.shape[1]
        self.autoencoder = TextAutoencoder(
            input_dim=input_dim,
            hidden_dim=self.config.hidden_dim,
            latent_dim=self.config.latent_dim,
            dropout_rate=self.config.dropout_rate
        )
        
        if torch.cuda.is_available():
            self.autoencoder = self.autoencoder.cuda()
        
        # Preparar datos
        train_tensor = torch.FloatTensor(embeddings)
        if torch.cuda.is_available():
            train_tensor = train_tensor.cuda()
        
        # Configurar entrenamiento
        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=self.config.learning_rate)
        criterion = nn.MSELoss()
        
        # Entrenar
        self.autoencoder.train()
        logger.info("Entrenando autoencoder...")
        
        for epoch in range(self.config.num_epochs):
            total_loss = 0
            num_batches = 0
            
            for i in range(0, len(train_tensor), self.config.batch_size):
                batch = train_tensor[i:i + self.config.batch_size]
                
                optimizer.zero_grad()
                reconstructed, _ = self.autoencoder(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}, Loss: {avg_loss:.4f}")
        
        logger.info("Entrenamiento de autoencoder completado")
    
    def train_binary_classifier(self, embeddings: np.ndarray, labels: np.ndarray) -> None:
        """Entrena clasificador binario para distinguir friction_score 0 vs 1."""
        
        # Solo entrenar en clases 0 y 1
        mask_01 = np.isin(labels, [0, 1])
        X_01 = embeddings[mask_01]
        y_01 = labels[mask_01]
        
        logger.info(f"Entrenando clasificador binario 0 vs 1 con {len(X_01)} muestras")
        
        self.classifier_01 = LogisticRegression(random_state=self.config.random_seed, max_iter=1000)
        self.classifier_01.fit(X_01, y_01)
        
        # Evaluar en datos de entrenamiento
        train_acc = self.classifier_01.score(X_01, y_01)
        logger.info(f"Accuracy del clasificador binario en entrenamiento: {train_acc:.3f}")
    
    def calibrate_threshold(self, val_df: pd.DataFrame) -> Dict:
        """Calibra threshold usando datos de validación."""
        
        logger.info("Calibrando threshold en datos de validación...")
        
        # Obtener embeddings de validación
        val_texts = val_df["text"].tolist()
        val_labels = val_df["friction_score"].astype(int).tolist()
        val_embeddings = self.get_text_embeddings(val_texts)
        val_embeddings_scaled = self.scaler.transform(val_embeddings)
        
        # Calcular errores de reconstrucción
        val_tensor = torch.FloatTensor(val_embeddings_scaled)
        if torch.cuda.is_available():
            val_tensor = val_tensor.cuda()
        
        reconstruction_errors = self.autoencoder.get_reconstruction_error(val_tensor)
        
        # Separar errores por clase para análisis
        errors_by_class = {}
        for class_id in [0, 1, 2]:
            mask = np.array(val_labels) == class_id
            if mask.sum() > 0:
                errors_by_class[class_id] = reconstruction_errors[mask]
                logger.info(f"Clase {class_id}: {mask.sum()} muestras, error medio: {np.mean(errors_by_class[class_id]):.4f}")
        
        # Calcular threshold usando solo clases 0 y 1
        errors_01 = np.concatenate([errors_by_class.get(0, []), errors_by_class.get(1, [])])
        
        if len(errors_01) == 0:
            logger.warning("No hay muestras de clase 0 o 1 en validación, usando threshold por defecto")
            self.threshold = np.percentile(reconstruction_errors, self.config.threshold_quantile * 100)
            best_q = self.config.threshold_quantile
        else:
            # Grid search para encontrar mejor threshold
            best_f1 = -1
            best_threshold = None
            best_q = None
            
            for q in self.config.threshold_search_range:
                threshold_candidate = np.percentile(errors_01, q * 100)
                
                # Predecir con este threshold
                predictions = self._predict_with_threshold(
                    val_embeddings_scaled, val_labels, threshold_candidate
                )
                
                # Calcular F1 macro
                f1_macro = f1_score(val_labels, predictions, average='macro', labels=[0, 1, 2])
                
                if f1_macro > best_f1:
                    best_f1 = f1_macro
                    best_threshold = threshold_candidate
                    best_q = q
            
            self.threshold = best_threshold
            logger.info(f"Mejor threshold: {self.threshold:.4f} (quantile {best_q:.3f}, F1-macro: {best_f1:.3f})")
        
        # Guardar metadata del threshold
        self.threshold_metadata = {
            "threshold": float(self.threshold),
            "quantile": float(best_q),
            "errors_by_class": {str(k): v.tolist() for k, v in errors_by_class.items()},
            "validation_samples": len(val_df),
            "timestamp": pd.Timestamp.now().isoformat(),
            "random_seed": self.config.random_seed
        }
        
        return self.threshold_metadata
    
    def _predict_with_threshold(self, embeddings: np.ndarray, true_labels: List[int], threshold: float) -> np.ndarray:
        """Predice usando threshold dado."""
        
        # Calcular errores de reconstrucción
        embeddings_tensor = torch.FloatTensor(embeddings)
        if torch.cuda.is_available():
            embeddings_tensor = embeddings_tensor.cuda()
        
        reconstruction_errors = self.autoencoder.get_reconstruction_error(embeddings_tensor)
        
        predictions = []
        for i, error in enumerate(reconstruction_errors):
            if error > threshold:
                predictions.append(2)  # OOD/anomaly
            else:
                # Clasificar entre 0 y 1
                embedding = embeddings[i:i+1]
                pred_01 = self.classifier_01.predict(embedding)[0]
                predictions.append(pred_01)
        
        return np.array(predictions)
    
    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None, 
              output_dir: str = "friction_model"):
        """Entrena el modelo completo (autoencoder + clasificador binario)."""
        
        # PASO 1: Preparar datos de entrenamiento (solo 0,1)
        train_embeddings, train_labels = self.prepare_training_data(train_df)
        
        # PASO 2: Entrenar autoencoder
        val_embeddings = None
        if val_df is not None and len(val_df) > 0:
            val_texts = val_df["text"].tolist()
            val_embeddings_raw = self.get_text_embeddings(val_texts)
            val_embeddings = self.scaler.transform(val_embeddings_raw)
        
        self.train_autoencoder(train_embeddings, val_embeddings)
        
        # PASO 3: Entrenar clasificador binario 0 vs 1
        self.train_binary_classifier(train_embeddings, train_labels)
        
        # PASO 4: Calibrar threshold si hay datos de validación
        if val_df is not None and len(val_df) > 0:
            self.calibrate_threshold(val_df)
        else:
            logger.warning("No hay datos de validación, usando threshold por defecto")
            self.threshold = 0.1  # Threshold conservador por defecto
        
        # PASO 5: Guardar modelo
        self.save_model(output_dir)
        
        logger.info(f"Entrenamiento completado. Modelo guardado en {output_dir}")
    
    def predict_friction(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Predice niveles de fricción usando autoencoder + OOD detection."""
        if self.autoencoder is None or self.classifier_01 is None or self.threshold is None:
            raise ValueError("Modelo debe estar entrenado y calibrado")
        
        # Obtener embeddings
        embeddings = self.get_text_embeddings(texts)
        embeddings_scaled = self.scaler.transform(embeddings)
        
        # Calcular errores de reconstrucción
        embeddings_tensor = torch.FloatTensor(embeddings_scaled)
        if torch.cuda.is_available():
            embeddings_tensor = embeddings_tensor.cuda()
        
        reconstruction_errors = self.autoencoder.get_reconstruction_error(embeddings_tensor)
        
        predictions = []
        confidence_scores = []
        
        for i, error in enumerate(reconstruction_errors):
            if error > self.threshold:
                # OOD detection: friction_score = 2
                predictions.append(2)
                confidence_scores.append(error)  # Error como medida de confianza para OOD
            else:
                # Clasificar entre 0 y 1
                embedding = embeddings_scaled[i:i+1]
                pred_01 = self.classifier_01.predict(embedding)[0]
                pred_proba = self.classifier_01.predict_proba(embedding)[0]
                confidence = np.max(pred_proba)  # Confianza del clasificador binario
                
                predictions.append(pred_01)
                confidence_scores.append(confidence)
        
        return np.array(predictions), np.array(confidence_scores)
    
    def save_model(self, output_dir: str):
        """Guarda todos los componentes del modelo."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Guardar autoencoder
        torch.save(self.autoencoder.state_dict(), os.path.join(output_dir, "autoencoder.pth"))
        
        # Guardar clasificador binario
        import joblib
        joblib.dump(self.classifier_01, os.path.join(output_dir, "classifier_01.pkl"))
        
        # Guardar scaler
        joblib.dump(self.scaler, os.path.join(output_dir, "scaler.pkl"))
        
        # Guardar threshold y metadata
        with open(os.path.join(output_dir, "threshold.json"), "w", encoding="utf-8") as f:
            safe_json_dump(self.threshold_metadata, f, indent=2, ensure_ascii=False)
        
        # Guardar configuración
        config_dict = {
            "model_name": self.config.model_name,
            "max_length": self.config.max_length,
            "hidden_dim": self.config.hidden_dim,
            "latent_dim": self.config.latent_dim,
            "dropout_rate": self.config.dropout_rate,
            "threshold": float(self.threshold) if self.threshold else None,
            "random_seed": self.config.random_seed
        }
        
        with open(os.path.join(output_dir, "model_config.json"), "w", encoding="utf-8") as f:
            safe_json_dump(config_dict, f, indent=2)
        
        logger.info(f"Modelo completo guardado en {output_dir}")
    
    def load_model(self, model_dir: str):
        """Carga modelo completo desde disco."""
        import joblib
        
        # Cargar configuración
        with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        
        # Cargar text encoder
        self.text_encoder = AutoModel.from_pretrained(self.config.model_name)
        if torch.cuda.is_available():
            self.text_encoder = self.text_encoder.cuda()
        
        # Cargar autoencoder
        # Necesitamos saber las dimensiones, las obtenemos de un embedding de prueba
        dummy_embedding = self.get_text_embeddings(["test"])
        input_dim = dummy_embedding.shape[1]
        
        self.autoencoder = TextAutoencoder(
            input_dim=input_dim,
            hidden_dim=config_dict["hidden_dim"],
            latent_dim=config_dict["latent_dim"],
            dropout_rate=config_dict["dropout_rate"]
        )
        self.autoencoder.load_state_dict(torch.load(os.path.join(model_dir, "autoencoder.pth")))
        if torch.cuda.is_available():
            self.autoencoder = self.autoencoder.cuda()
        
        # Cargar clasificador y scaler
        self.classifier_01 = joblib.load(os.path.join(model_dir, "classifier_01.pkl"))
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        
        # Cargar threshold
        with open(os.path.join(model_dir, "threshold.json"), "r", encoding="utf-8") as f:
            self.threshold_metadata = json.load(f)
            self.threshold = self.threshold_metadata["threshold"]
        
        logger.info(f"Modelo cargado desde {model_dir}")
    
    def evaluate_model(self, test_df: pd.DataFrame) -> Dict:
        """Evalúa el modelo en datos de test con métricas específicas para OOD."""
        
        # LEAKAGE PREVENTION: Solo usar 'text' como input, friction_score solo como target
        texts = test_df["text"].tolist()
        y_true = test_df["friction_score"].astype(int).tolist()
        
        # QA: Verificar que test contiene todas las clases esperadas
        unique_classes = sorted(set(y_true))
        logger.info(f"Clases en test set: {unique_classes}")
        
        # Predecir
        y_pred, confidence = self.predict_friction(texts)
        
        # Calcular métricas básicas
        report = classification_report(y_true, y_pred, output_dict=True, labels=[0, 1, 2], zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        
        # Métricas específicas para detección OOD
        # ROC-AUC para detección de anomalías (clase 2 vs resto)
        y_true_binary = [1 if label == 2 else 0 for label in y_true]  # 1 = anomaly (clase 2), 0 = normal (clases 0,1)
        
        # Para ROC-AUC, necesitamos scores de anomalía
        # Recalcular errores de reconstrucción para usar como scores
        embeddings = self.get_text_embeddings(texts)
        embeddings_scaled = self.scaler.transform(embeddings)
        embeddings_tensor = torch.FloatTensor(embeddings_scaled)
        if torch.cuda.is_available():
            embeddings_tensor = embeddings_tensor.cuda()
        
        reconstruction_errors = self.autoencoder.get_reconstruction_error(embeddings_tensor)
        
        # Calcular ROC-AUC solo si hay muestras de ambas clases
        roc_auc_ood = None
        if len(set(y_true_binary)) > 1:
            roc_auc_ood = roc_auc_score(y_true_binary, reconstruction_errors)
        
        # Métricas por clase
        class_metrics = {}
        for class_id in [0, 1, 2]:
            class_mask = np.array(y_true) == class_id
            pred_mask = np.array(y_pred) == class_id
            
            if class_mask.sum() > 0:
                class_metrics[f"class_{class_id}_count_true"] = int(class_mask.sum())
                class_metrics[f"class_{class_id}_count_pred"] = int(pred_mask.sum())
                
                if pred_mask.sum() > 0:
                    class_confidence = confidence[pred_mask]
                    class_metrics[f"class_{class_id}_avg_confidence"] = float(np.mean(class_confidence))
                    class_metrics[f"class_{class_id}_std_confidence"] = float(np.std(class_confidence))
        
        # Análisis específico de clase 2 (OOD)
        class_2_recall = report.get('2', {}).get('recall', 0.0)
        class_2_precision = report.get('2', {}).get('precision', 0.0)
        
        # Distribución de errores de reconstrucción por clase
        error_stats = {}
        for class_id in [0, 1, 2]:
            class_mask = np.array(y_true) == class_id
            if class_mask.sum() > 0:
                class_errors = reconstruction_errors[class_mask]
                error_stats[f"class_{class_id}_error_mean"] = float(np.mean(class_errors))
                error_stats[f"class_{class_id}_error_std"] = float(np.std(class_errors))
                error_stats[f"class_{class_id}_error_median"] = float(np.median(class_errors))
        
        results = {
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "class_metrics": class_metrics,
            "error_statistics": error_stats,
            "overall_accuracy": float(np.mean(y_pred == y_true)),
            "macro_f1": report['macro avg']['f1-score'],
            "weighted_f1": report['weighted avg']['f1-score'],
            # Métricas específicas para OOD
            "ood_detection_auc": float(roc_auc_ood) if roc_auc_ood is not None else None,
            "class_2_recall": float(class_2_recall),
            "class_2_precision": float(class_2_precision),
            "threshold_used": float(self.threshold),
            "threshold_metadata": self.threshold_metadata,
            # Datos para análisis posterior
            "predictions": y_pred.tolist(),
            "confidence_scores": confidence.tolist(),
            "reconstruction_errors": reconstruction_errors.tolist(),
            "true_labels": y_true
        }
        
        # Logging de resultados clave
        logger.info(f"=== RESULTADOS DE EVALUACIÓN ===")
        logger.info(f"Accuracy general: {results['overall_accuracy']:.3f}")
        logger.info(f"F1-Score macro: {results['macro_f1']:.3f}")
        logger.info(f"Recall clase 2 (OOD): {results['class_2_recall']:.3f}")
        logger.info(f"Precision clase 2 (OOD): {results['class_2_precision']:.3f}")
        if roc_auc_ood is not None:
            logger.info(f"ROC-AUC detección OOD: {results['ood_detection_auc']:.3f}")
        logger.info(f"Threshold usado: {results['threshold_used']:.4f}")
        logger.info("LEAKAGE PREVENTION: Evaluación usando solo 'text' como input")
        
        return results

def main():
    """Función principal para entrenar y evaluar el modelo autoencoder."""
    config = ModelConfig()
    model = FrictionAutoencoderDetector(config)
    
    # Cargar datos
    train_df = pd.read_json("processed_data/train.jsonl", lines=True)
    val_df = pd.read_json("processed_data/val.jsonl", lines=True)
    test_df = pd.read_json("processed_data/test.jsonl", lines=True)
    
    # QA: Verificar distribuciones antes del entrenamiento
    logger.info("=== DISTRIBUCIONES DE DATOS ===")
    for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        counts = df['friction_score'].value_counts().sort_index()
        logger.info(f"{name}: {dict(counts)}")
    
    # Entrenar modelo (incluye filtrado automático de friction_score=2 en train)
    model.train(train_df, val_df)
    
    # Evaluar
    results = model.evaluate_model(test_df)
    
    # Guardar resultados
    with open("autoencoder_evaluation_results.json", "w", encoding="utf-8") as f:
        safe_json_dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info("Entrenamiento y evaluación de autoencoder completados")

if __name__ == "__main__":
    main()
