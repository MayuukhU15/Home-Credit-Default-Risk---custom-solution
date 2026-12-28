# Home Credit Default Risk - End-to-End ML Pipeline

*This repository contains an end-to-end Machine Learning pipeline implemented to predict whether a customer is likely to default on a loan.*


 

## Project Overview 📌

 - **Objective**: Predict the probability of a client defaulting on a loan (binary classification).
 - **Evaluation Metric**: Area Under the Receiver Operating Characteristic Curve (ROC-AUC).
 - **Target Dataset**: Home Credit Default Risk competition dataset.
 - **Honest Cross-Fit OOF AUC**: *0.76936*

## 🛠️ Pipeline Architecture

The project uses a diverse blend of modern gradient boosting models trained across 5-fold cross-validation with multiple random seeds to ensure robust, generalized, and stable predictions.

 - **Model Members Trained**:
	 - *LightGBM (lgb)*: Standard LightGBM models trained on different seeds (17, 71, 113). Temporal-Link LightGBM (lgbs): Explores
	   temporal/sequential linkages between applications.
	 - *CatBoost (cat)*: Robust out-of-the-box categorical feature handling model (17, 71).
  	 - *Neighbor-Feature LightGBM (nbr)*: Integrates nearest-neighbor-based feature engineering (17, 71).
  	 - *XGBoost (xgb)*: Extreme Gradient Boosting models for diverse gradient boosting trees integration (17, 71).
 - **Ensembling & Blending**:
Instead of a simple average, the pipeline utilizes an advanced Out-of-Fold (OOF) blending strategy. OOF predictions from all 12 model configurations are optimized to find the ideal weighted blend, preventing data leakage and yielding an honest validation score.

## Notebook Structure & Workflow 📂

 - **Environment Setup**: Installation of exact dependency versions (numpy, pandas, scikit-learn, lightgbm, xgboost, catboost, gdown) to 
   ensure reproducibility.  Sets GCI_THREADS = 2 to optimize performance
   on standard Colab runtimes. 
 - **Google Drive Integration**: Mounts Google Drive to persist train/test data, python scripts, models, and predictions.
 - **Directory and Path Validation**: Safely checks and maps working directories using Python's pathlib library.
 - **One-Fold Smoke Test**: Executes a single fold of the LightGBM model to ensure paths, scripts, and inputs are working perfectly before    
   initiating a massive run.
  - **Full Model Suite Training**: Iterates over all 12 model-seed configurations across 5 folds sequentially.
 - **OOF Optimization & Export**: Blends the models, calculates the overall Cross-Fit OOF AUC, and exports/downloads the final prediction
   submission (submission.csv) along with a full pipeline run report    
   (submission_report.json).

## ⏱️ Execution & Resource Benchmarks

 - *Total Training Time*: ~5 hours 30 minutes (all 12 configurations, 5
   folds each). 
 - *Blending & Evaluation Time*: ~1 hour.
 - *Runtime    Environment*: Google Colaboratory (Standard CPU/GPU
   instance).

## 🚀 How to Run

 - Clone this repository to your local system or upload the notebook to
   Google Drive.
 - Ensure your input files (train.csv, test.csv, sample_submission.csv)
   are placed in the /input/ directory of your workspace.
 - Configure your working directory in Cell 4: 
	%cd "/content/drive/MyDrive/your_directory"
 - Run all cells to train, validate, blend, and download your optimal
   submission.

## Dataset link

 - https://www.kaggle.com/datasets/mayuukhupadhyay/home-credit-default-risk-modified-dataset
