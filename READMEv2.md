# Conversational Friction Detection in Human–AI Interactions

## Project Overview

This repository contains the complete experimental pipeline for a Master's thesis in Deep Learning and Artificial Intelligence. The research investigates whether conversational friction in human–AI interactions can be automatically detected and classified.

**Friction** is defined as states of frustration, misalignment, or conflict that occur during dialogue. We classify friction into three levels:
- **Class 0**: No friction (neutral, satisfied, excited)
- **Class 1**: Light friction (dissatisfied)  
- **Class 2**: High friction (fearful, apologetic, abusive)

## Dataset

The work uses conversational data from the **EmoWOZ dataset** (emotion-aware task-oriented dialogue). Only **user turns** are used for model training to focus on human-expressed friction signals.

Dataset format (JSONL):
```json
{
  "conversation_id": "string",
  "turn_id": "integer",
  "speaker": "user",
  "text": "string",
  "friction_score": 0|1|2
}