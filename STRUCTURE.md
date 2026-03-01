# Repository Structure

This repository contains the material produced during the development of a Master's thesis on friction detection in human–AI conversations.

The structure reflects the way the work was carried out during the research process and has been kept unchanged to preserve traceability.

## Python scripts

All Python scripts are located in the repository root.
The main analysis is executed using:

- `260220_main_pipeline_v2.py`

Other `.py` files correspond to supporting modules or alternative experiment runners used during development.

## Notebooks

The notebooks are organised by filename prefix:

### USED_*  
Notebooks with this prefix correspond to the core analysis steps of the project.  
They represent the main data preparation, evaluation, and experimentation workflow used to support the thesis results.

### EXPL_*  
Notebooks with this prefix contain exploratory work carried out during the research process.  
They include intermediate experiments, alternative approaches, and analyses that informed decisions but are not part of the final pipeline.

### Archived_Discarded/  
This folder contains notebooks and artifacts from approaches that were tested and later discarded.  
They are preserved for completeness and transparency but are not used in the final analysis.

## Data and configuration files

Data files (`.json`, `.jsonl`) and configuration files are currently located in the repository root.  
This layout is intentional, as the code relies on relative paths and assumes execution from the repository root directory.

## Important note on paths

The code and notebooks assume execution from the repository root and rely on relative imports and file paths.  
For this reason, files and folders should not be moved without updating the corresponding code.