# TFM – Friction Analysis in Human–AI Interactions

## Objetivo

Este Trabajo Fin de Máster desarrolla un sistema experimental para analizar y caracterizar fricciones en interacciones entre usuarios humanos y sistemas basados en modelos de lenguaje, evaluando la viabilidad de detectar interacciones de alta fricción mediante enfoques interpretables y pipelines de evaluación controlada.

El objetivo principal no es construir un sistema productivo, sino explorar de forma empírica y razonada si es posible identificar patrones de fricción relevantes en conversaciones humano–IA y evaluar distintas aproximaciones para su detección.

---

## Aproximación

El trabajo se apoya en un enfoque experimental e iterativo que combina:

- Normalización y estructuración de conversaciones multi-turno
- Definición y uso de rúbricas interpretables para caracterizar fricción y no fricción
- Generación de conjuntos de evaluación (blind evaluation)
- Comparación de distintos enfoques (incluyendo embeddings y modelos más estructurados)
- Análisis de resultados y toma de decisiones basada en evidencia empírica

El repositorio refleja deliberadamente este proceso iterativo, incluyendo aproximaciones exploradas y posteriormente descartadas.

---

## Repository Structure

Los notebooks están etiquetados explícitamente según su rol en el proceso de investigación:

- **USED_***  
  Notebooks que soportan el pipeline principal y los resultados actuales del TFM.

- **EXPLORATION_***  
  Trabajo exploratorio, análisis intermedios o comparativas.

- **DISCARDED_***  
  Aproximaciones probadas que no ofrecieron resultados suficientes (por ejemplo, ciertos enfoques basados únicamente en embeddings).

---

## Status actual

- El sistema se encuentra en una fase experimental avanzada.
- Existen resultados preliminares que permiten evaluar la viabilidad del enfoque.
- Se han identificado limitaciones claras, especialmente en la detección de interacciones de fricción de nivel alto.
- El trabajo se plantea como una base para iteraciones posteriores y posibles extensiones.

---

## Notas

Este repositorio no debe interpretarse como un proyecto software cerrado, sino como el soporte técnico de un proceso de investigación académica.
