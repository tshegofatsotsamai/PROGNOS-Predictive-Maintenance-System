# PROGNOS: An Intelligent Predictive Maintenance System for Industrial Equipment

**PROGNOS** is an intelligent predictive maintenance system developed to identify potential equipment failure risks through machine learning and explainable artificial intelligence.

The system analyses historical turbofan engine sensor measurements, applies engineered features to a trained XGBoost classification model, and classifies equipment into Low, Medium, and High failure-risk categories.

Beyond prediction, PROGNOS translates model outputs into interpretable health scores, SHAP-based explanations, and maintenance recommendations, providing a structured decision-support interface for equipment monitoring.

**Live Application:** [Explore PROGNOS](https://prognos-predictive-maintenance-system.streamlit.app/)

<img width="1914" height="774" alt="Screenshot 2026-11-27 220358" src="https://github.com/user-attachments/assets/27a36c56-2fe6-435f-9611-e1ec5e67c54d" />

---

## 1. Problem Statement

Traditional maintenance strategies often rely on scheduled inspections or corrective maintenance after equipment failure has occurred.

Although these approaches are widely used, they can result in unnecessary maintenance activities, unexpected equipment downtime, and increased operational costs.

Predictive maintenance offers an alternative by using historical operational data and machine learning to identify patterns associated with equipment degradation and potential failure.

However, identifying elevated failure risk is only part of the problem. Maintenance personnel also need to understand the factors contributing to a prediction and determine the appropriate response.

PROGNOS addresses these challenges by combining failure-risk classification, model explainability, equipment health scoring, and maintenance recommendations within a single interactive application.

## 2. System Overview

PROGNOS implements an end-to-end machine learning workflow using the NASA C-MAPSS turbofan engine degradation dataset.

For each engine, the system processes its sensor history and generates a failure-risk classification based on its engineered operating characteristics.

The resulting predictions are presented through an interactive Streamlit dashboard.

The system provides the following capabilities:

- **Failure-Risk Classification:** Classifies engine operating conditions into Low, Medium, and High risk categories.
- **Equipment Health Scoring:** Converts predicted class probabilities into a numerical health score ranging from 0 to 100.
- **Model Explainability:** Uses SHAP to identify the sensor features contributing to individual predictions.
- **Maintenance Recommendations:** Associates predicted risk categories with appropriate maintenance actions.
- **Fleet Monitoring:** Provides an overview of engine conditions and their corresponding risk classifications.
- **Engine-Level Analysis:** Allows individual engines to be examined in greater detail.
- **Risk Analysis:** Presents fleet-wide risk distributions and trends.
- **Model Performance Evaluation:** Provides access to the model's evaluation results.
- **Historical Simulation:** Replays recorded engine operating cycles to demonstrate how risk classifications evolve over time.

## 3. Dataset

### NASA C-MAPSS Turbofan Engine Degradation Dataset

PROGNOS uses the **NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset, specifically the FD001 subset.

The dataset contains simulated turbofan engine operating conditions and degradation patterns across multiple operating cycles.

FD001 consists of:

| Dataset | Description | Engines |
|---|---|---:|
| Training | Engines recorded until actual failure | 100 |
| Testing | Engines recorded up to an earlier cutoff point | 100 |
| RUL Reference | Actual remaining useful life at each test engine's final recorded cycle | 100 |

Each engine is represented by operational settings and 21 sensor measurements recorded over successive operating cycles.

### Dataset Features

The original dataset contains:

- Engine identifier (`unit_number`)
- Operating cycle (`time_cycles`)
- Three operational settings (`setting_1`, `setting_2`, `setting_3`)
- Twenty-one sensor measurements (`sensor_1` to `sensor_21`)

These measurements provide information about the engine's operating conditions and degradation behaviour.

### Remaining Useful Life (RUL)

Remaining Useful Life represents the estimated number of operating cycles remaining before an engine reaches failure.

It is derived from the dataset rather than supplied as a direct model input.

For the training dataset, engines are observed until failure:

\[
RUL = C_{\max} - C_t
\]

Where:

- \(C_{\max}\) is the final operating cycle of the engine.
- \(C_t\) is the current operating cycle.

The testing engines are truncated before failure. Their remaining useful life is therefore calculated using the reference RUL values supplied with the dataset.

RUL is subsequently used to construct the classification labels.

Importantly, RUL is excluded from the model's input features to prevent target leakage.

## 4. Risk Classification

Rather than predicting an exact failure date, PROGNOS formulates the problem as a three-class classification task.

The RUL values are converted into the following risk categories:

| Risk Category | RUL Condition | Interpretation |
|---|---|---|
| High | RUL ≤ 30 cycles | Elevated failure risk requiring priority inspection |
| Medium | 30 < RUL ≤ 100 cycles | Increased risk requiring closer monitoring |
| Low | RUL > 100 cycles | Lower estimated failure risk under current operating conditions |

These thresholds are defined in the project configuration and applied consistently during target construction.

The classification approach allows the system to communicate equipment condition through actionable risk categories.

## 5. Feature Engineering and Preprocessing

Raw sensor measurements do not always capture the temporal behaviour associated with equipment degradation.

PROGNOS therefore applies feature engineering to extract additional information from the historical sensor measurements.

### Rolling Statistical Features

For each of the 21 sensor measurements, the system calculates:

- Rolling Mean
- Rolling Standard Deviation

A rolling window of five operating cycles is used.

These features help capture changes in sensor behaviour over time, including variations in operating conditions and potential degradation patterns.

Rolling calculations are grouped by engine to ensure that observations from different engines are never combined within the same window.

### Final Feature Representation

The engineered feature set consists of:

| Feature Group | Number of Features |
|---|---:|
| Original sensor measurements | 21 |
| Rolling means | 21 |
| Rolling standard deviations | 21 |
| Operational settings | 3 |
| Operating cycle | 1 |
| **Total** | **67** |

The resulting representation provides the XGBoost classifier with both the original sensor measurements and additional temporal information.

The same preprocessing implementation is used during model training and application inference to maintain consistency.

## 6. Machine Learning Model

### XGBoost Classification

PROGNOS uses **Extreme Gradient Boosting (XGBoost)** as its primary classification algorithm.

XGBoost is an ensemble learning technique that builds decision trees sequentially, with each successive tree learning from errors made by the previous trees.

It is particularly useful for structured and tabular datasets and can model nonlinear relationships between operational sensor measurements and equipment failure risk.

The model predicts one of three classes:

- Low Risk
- Medium Risk
- High Risk

### Model Training Strategy

The training pipeline explores different model configurations to address class imbalance and improve classification performance.

The investigated approaches include:

- Class-weighted learning.
- Balanced sample weighting.
- SMOTE-based resampling.
- Validation-based adjustment of classification decision preferences.

Model selection and configuration tuning are performed using a validation split derived from the training engines.

The selected configuration is subsequently refitted using the full training dataset and evaluated against the separate NASA FD001 testing dataset.

The testing dataset is reserved for final evaluation rather than repeated model tuning.

### Model Evaluation

Because missing a high-risk engine can have significant maintenance implications, evaluation considers more than overall accuracy.

The model is assessed using:

| Metric | Purpose |
|---|---|
| Accuracy | Measures the proportion of correctly classified observations |
| Precision | Measures how many predicted instances of a class are correct |
| Recall | Measures how many actual instances of a class are identified |
| F1-Score | Balances precision and recall |
| Confusion Matrix | Shows the distribution of correct and incorrect classifications |

Particular attention is given to High-risk recall because failing to identify an engine approaching failure is an important limitation in predictive maintenance applications.

Actual evaluation results are available in the application's Model Performance section and the generated model metrics.

## 7. Equipment Health Scoring

In addition to risk classification, PROGNOS generates an equipment health score between 0 and 100.

The score is derived directly from the probability distribution produced by the XGBoost classifier.

The calculation is:

\[
HealthScore = 100 \times
[P(Low) + 0.5P(Medium) + 0P(High)]
\]

Where:

- \(P(Low)\) represents the predicted probability of Low risk.
- \(P(Medium)\) represents the predicted probability of Medium risk.
- \(P(High)\) represents the predicted probability of High risk.

The weighting system assigns:

| Risk Category | Health Weight |
|---|---:|
| Low | 1.0 |
| Medium | 0.5 |
| High | 0.0 |

This produces a probability-weighted health indicator rather than an arbitrary score.

A higher score indicates a more favourable predicted equipment condition, while a lower score indicates increased predicted failure risk.

## 8. Explainable Artificial Intelligence (XAI)

A key component of PROGNOS is model interpretability.

Machine learning predictions are more useful in operational environments when users can understand the factors influencing the model's decisions.

To address this, PROGNOS integrates **SHAP (SHapley Additive exPlanations)**.

SHAP applies Shapley value concepts from cooperative game theory to quantify the contribution of individual features to a model prediction.

The project uses SHAP's `TreeExplainer` with the trained XGBoost model.

### Explainability Capabilities

The application provides:

**Individual Prediction Explanations**

Identifies the sensor measurements and engineered features that contribute positively or negatively to an individual prediction.

**Global Feature Importance**

Provides an overview of the features that have the greatest influence on model predictions, including analysis of the High-risk class.

This allows users to move beyond simply viewing a risk classification and investigate the underlying factors contributing to it.

## 9. Maintenance Recommendations

PROGNOS translates predicted risk categories into corresponding maintenance actions.

| Risk Level | Recommended Action | Urgency |
|---|---|---|
| Low | Routine equipment monitoring | Scheduled |
| Medium | Increased monitoring and planned inspection | Upcoming operating cycle |
| High | Priority equipment inspection | Immediate |

These recommendations provide a structured starting point for maintenance decisions.

They are generated according to the predicted risk category and are intended to support, rather than replace, professional maintenance assessments.

## 10. Historical Engine Simulation

The application includes a historical simulation feature that replays recorded engine operating cycles sequentially.

Rather than generating artificial sensor readings, the simulation uses historical observations from the NASA C-MAPSS dataset.

Each cycle passes through the same prediction and health-scoring components used elsewhere in the application.

This allows users to observe how an engine's predicted risk category and health score change as additional operating cycles are processed.

The simulation demonstrates the system's ability to monitor changing equipment conditions over time.

## 11. Application Architecture

PROGNOS is structured into separate components responsible for the application interface, data processing, model training, prediction services, and explainability.

### Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning utilities and evaluation |
| XGBoost | Failure-risk classification |
| Imbalanced-learn | Class imbalance handling |
| SHAP | Model explainability |
| Streamlit | Interactive web application |
| PyArrow | Data processing support |

### Project Structure

```text
PROGNOS-Predictive-Maintenance-System/
│
├── artifacts/
│   └── Trained model files, encoders and evaluation metrics
│
├── data/
│   └── NASA C-MAPSS FD001 dataset
│
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Fleet_Monitoring.py
│   ├── 3_Engine_Analysis.py
│   ├── 4_Risk_Analysis.py
│   ├── 5_Explainability.py
│   ├── 6_Maintenance.py
│   ├── 7_Model_Performance.py
│   └── 8_Live_Simulation.py
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── model_service.py
│   ├── health_score.py
│   ├── explainability.py
│   ├── recommendations.py
│   ├── simulation.py
│   ├── data_loader.py
│   └── theme.py
│
├── static/
│   └── Application static assets
│
├── app.py
├── run_project.py
├── requirements.txt
├── INTEGRATION_NOTES.md
└── README.md
```

### Core Components

| Component | Responsibility |
|---|---|
| `app.py` | Main Streamlit application entry point |
| `run_project.py` | Integrated launcher for dataset validation, model training and application startup |
| `src/preprocessing.py` | RUL construction and rolling statistical feature engineering |
| `src/train.py` | XGBoost model training, configuration selection and evaluation |
| `src/model_service.py` | Loading the trained model and generating predictions |
| `src/health_score.py` | Converting predicted probabilities into health scores |
| `src/explainability.py` | Generating SHAP-based explanations |
| `src/recommendations.py` | Generating maintenance recommendations |
| `src/simulation.py` | Processing historical engine cycles |
| `src/config.py` | Central configuration for thresholds, feature definitions and recommendations |

The modular structure separates the machine learning pipeline from the dashboard interface, making the application easier to maintain and extend.

## 12. Running the Application Locally

### Prerequisites

- Python 3.10 or later.
- Git.
- NASA C-MAPSS FD001 dataset files.

### Clone the Repository

```bash
git clone https://github.com/tshegofatsotsamai/PROGNOS-Predictive-Maintenance-System.git

cd PROGNOS-Predictive-Maintenance-System
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Prepare the Dataset

Place the NASA FD001 training, testing and RUL reference files inside the `data/` directory.

The application accepts either CSV or original NASA text files:

```text
data/
├── train_FD001.csv
├── test_FD001.csv
└── RUL_FD001.csv
```

Alternatively, use the original `.txt` files.

### Launch the Application

```bash
python run_project.py
```

The integrated launcher validates the dataset, trains the model when the required artifacts are missing, and starts the Streamlit application.

To intentionally retrain the model:

```bash
python run_project.py --retrain
```

The application can also be accessed through the hosted deployment:

**[Launch PROGNOS](https://prognos-predictive-maintenance-system.streamlit.app/)**

## 13. Limitations and Future Development

Although PROGNOS demonstrates an end-to-end predictive maintenance workflow, several limitations should be considered.

**Simulation-Based Dataset**

The system uses NASA's simulated turbofan engine degradation dataset. Its performance should not be assumed to transfer directly to real industrial equipment without further validation.

**Classification-Based Prediction**

The system predicts failure-risk categories rather than estimating an exact time-to-failure value.

**High-Risk Detection**

Identifying engines approaching failure is particularly important. High-risk recall remains an important performance consideration, and the achieved evaluation results should be interpreted alongside precision and other class-specific metrics.

**Operational Deployment**

The application currently operates as a decision-support dashboard using historical dataset observations. It is not connected to live industrial sensors or production equipment.

### Potential Future Improvements

- Integration with real-time industrial sensor data.
- Evaluation using additional industrial equipment datasets.
- Investigation of time-series deep learning approaches such as LSTM networks.
- Model drift monitoring and automated retraining.
- Integration with industrial maintenance management systems.

## 14. Intended Use

PROGNOS is an academic machine learning and decision-support project developed to demonstrate predictive maintenance, classification, feature engineering, and explainable artificial intelligence.

Its predictions and recommendations are intended for demonstration and research purposes.

The system does not constitute a certified industrial diagnostic solution. High-risk predictions should be investigated and verified by qualified maintenance personnel before operational decisions are made.

---

## Author

**Tshegofatso Samai**

BSc Mathematical and Computer Science

Sol Plaatje University

**Project:** Final-Year Capstone Project  
**Specialisation:** Artificial Intelligence and Machine Learning

**Technologies:** Python · Machine Learning · XGBoost · SHAP · Streamlit

[GitHub Profile](https://github.com/tshegofatsotsamai) · [PROGNOS Repository](https://github.com/tshegofatsotsamai/PROGNOS-Predictive-Maintenance-System) · [Live Application](https://prognos-predictive-maintenance-system.streamlit.app/)
