# Heart Disease Prediction Application

## 1. Introduction

The Heart Disease Prediction Application is a machine learning-based healthcare system developed to predict the likelihood of heart disease using clinical patient information. The application utilizes supervised learning techniques and provides an interactive web interface implemented with Streamlit for real-time predictions.

The system accepts multiple medical parameters as input, including age, blood pressure, cholesterol levels, chest pain type, electrocardiographic results, and other cardiovascular indicators. These features are processed using a trained machine learning model to determine whether a patient is at risk of heart disease.

The primary objective of this project is to demonstrate the practical application of machine learning techniques in healthcare analytics and predictive diagnosis support systems.

---

# 2. Project Objectives

The major objectives of this project are as follows:

* To develop a machine learning model capable of predicting heart disease using clinical attributes.
* To provide an interactive web-based interface for medical data input and prediction.
* To implement data preprocessing techniques including feature scaling.
* To demonstrate the application of supervised learning in healthcare analytics.
* To create a user-friendly decision support system for educational and research purposes.

---

# 3. System Overview

The application follows a standard machine learning prediction pipeline.

```text
Patient Information
        │
        ▼
Input Validation
        │
        ▼
Feature Encoding
        │
        ▼
Data Standardization
        │
        ▼
Machine Learning Model
        │
        ▼
Prediction Generation
        │
        ▼
Result Visualization
```

The system consists of four major components:

1. Dataset Preparation
2. Data Preprocessing
3. Machine Learning Model Training
4. Streamlit Web Application

---

# 4. Project Directory Structure

```text
Heart-Disease-Prediction/
│
├── app.py
├── Heart_Disease_prediction.ipynb
├── heart.csv
├── heart_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 5. Directory Description

## 5.1 app.py

The `app.py` file contains the Streamlit application responsible for:

* Loading the trained machine learning model
* Loading the feature scaler
* Creating the user interface
* Collecting patient information
* Performing data preprocessing
* Generating predictions
* Displaying results

The application serves as the deployment layer of the machine learning system.

---

## 5.2 Heart_Disease_prediction.ipynb

The Jupyter Notebook contains:

* Exploratory Data Analysis (EDA)
* Data preprocessing procedures
* Feature engineering
* Model training
* Model evaluation
* Performance comparison

The notebook represents the complete machine learning development workflow before deployment.

---

## 5.3 heart.csv

The dataset contains patient medical information used for training and evaluating the predictive model.

The dataset includes thirteen clinical features and one target variable indicating the presence or absence of heart disease.

---

## 5.4 heart_model.pkl

This file stores the trained machine learning model using Python Pickle serialization.

The model is loaded during application execution to perform predictions without retraining.

---

## 5.5 scaler.pkl

The scaler object stores feature normalization parameters obtained during training.

Standardization ensures that incoming user inputs follow the same distribution as the training dataset.

---

# 6. Technology Stack

The project utilizes the following technologies and libraries:

| Technology       | Purpose                                       |
| ---------------- | --------------------------------------------- |
| Python           | Core programming language                     |
| Streamlit        | Web application framework                     |
| NumPy            | Numerical computations                        |
| Scikit-Learn     | Machine learning algorithms and preprocessing |
| Pickle           | Model serialization                           |
| Pandas           | Data manipulation and analysis                |
| Matplotlib       | Data visualization                            |
| Jupyter Notebook | Experimental development environment          |

---

# 7. Dataset Description

The project uses a heart disease dataset containing clinical and demographic information about patients.

The dataset consists of the following features:

| Feature  | Description                          |
| -------- | ------------------------------------ |
| Age      | Age of the patient                   |
| Sex      | Gender of the patient                |
| CP       | Chest pain type                      |
| Trestbps | Resting blood pressure               |
| Chol     | Serum cholesterol level              |
| FBS      | Fasting blood sugar                  |
| RestECG  | Resting electrocardiographic results |
| Thalach  | Maximum heart rate achieved          |
| Exang    | Exercise-induced angina              |
| Oldpeak  | ST depression induced by exercise    |
| Slope    | Slope of peak exercise ST segment    |
| CA       | Number of major vessels              |
| Thal     | Thalassemia status                   |
| Target   | Presence or absence of heart disease |

---

# 8. Feature Description

## 8.1 Age

Represents the age of the patient in years.

Example:

```text
45
60
72
```

---

## 8.2 Sex

Represents the biological gender of the patient.

Encoding:

```text
Male   = 1
Female = 0
```

---

## 8.3 Chest Pain Type (CP)

The dataset contains four categories of chest pain.

| Value | Description      |
| ----- | ---------------- |
| 0     | Typical Angina   |
| 1     | Atypical Angina  |
| 2     | Non-Anginal Pain |
| 3     | Asymptomatic     |

---

## 8.4 Resting Blood Pressure (Trestbps)

Resting blood pressure measured in millimeters of mercury (mm Hg).

Example:

```text
120 mm Hg
140 mm Hg
```

---

## 8.5 Cholesterol (Chol)

Serum cholesterol level measured in milligrams per deciliter (mg/dl).

Example:

```text
200 mg/dl
250 mg/dl
```

---

## 8.6 Fasting Blood Sugar (FBS)

Indicates whether fasting blood sugar exceeds 120 mg/dl.

Encoding:

```text
Yes = 1
No  = 0
```

---

## 8.7 Resting ECG (RestECG)

Electrocardiographic results at rest.

| Value | Description                  |
| ----- | ---------------------------- |
| 0     | Normal                       |
| 1     | ST-T Wave Abnormality        |
| 2     | Left Ventricular Hypertrophy |

---

## 8.8 Maximum Heart Rate (Thalach)

Represents the maximum heart rate achieved during exercise.

Example:

```text
150
170
190
```

---

## 8.9 Exercise-Induced Angina (Exang)

Indicates whether exercise causes angina symptoms.

Encoding:

```text
Yes = 1
No  = 0
```

---

## 8.10 Oldpeak

Represents ST depression induced by exercise relative to rest.

Example:

```text
0.0
1.5
2.8
```

---

## 8.11 Slope

Represents the slope of the peak exercise ST segment.

| Value | Description |
| ----- | ----------- |
| 0     | Upsloping   |
| 1     | Flat        |
| 2     | Downsloping |

---

## 8.12 Number of Major Vessels (CA)

Represents the number of major vessels colored by fluoroscopy.

Possible values:

```text
0
1
2
3
```

---

## 8.13 Thalassemia (Thal)

The dataset contains three categories:

| Value | Description       |
| ----- | ----------------- |
| 1     | Normal            |
| 2     | Fixed Defect      |
| 3     | Reversible Defect |

---

# 9. Data Preprocessing Pipeline

The machine learning workflow includes several preprocessing stages.

---

## 9.1 Feature Selection

Relevant medical attributes are selected from the dataset to train the predictive model.

---

## 9.2 Data Cleaning

The dataset is checked for:

* Missing values
* Duplicate records
* Invalid entries
* Data consistency

---

## 9.3 Feature Encoding

Categorical variables are converted into numerical representations suitable for machine learning algorithms.

Examples include:

```text
Male   → 1
Female → 0

Yes → 1
No  → 0
```

---

## 9.4 Feature Scaling

The application applies standardization using a pre-trained scaler object.

The scaler ensures that all input variables follow the same statistical distribution used during model training.

This improves model performance and prediction reliability.

---

# 10. Machine Learning Workflow

The complete workflow consists of the following stages:

```text
Dataset Collection
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Data Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
Data Standardization
        │
        ▼
Model Training
        │
        ▼
Model Evaluation
        │
        ▼
Model Serialization
        │
        ▼
Streamlit Deployment
```
# 11. Model Training and Evaluation

The machine learning model was developed using supervised learning techniques on a structured healthcare dataset.

The training workflow includes:

* Data loading
* Exploratory Data Analysis (EDA)
* Data preprocessing
* Feature scaling
* Model training
* Model evaluation
* Model serialization

The trained model is stored as:

```text
heart_model.pkl
```

The feature scaler used during training is stored as:

```text
scaler.pkl
```

Both artifacts are loaded by the Streamlit application during runtime to ensure consistent preprocessing and prediction.

---

# 12. Model Serialization

The trained model and scaler are serialized using Python Pickle.

Example:

```python
pickle.dump(model, open("heart_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
```

The deployment application loads these objects as follows:

```python
model = pickle.load(open("heart_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
```

Model serialization eliminates the need for retraining during deployment and improves application efficiency.

---

# 13. Streamlit Application Architecture

The user interface is implemented using Streamlit, providing an interactive environment for entering patient information and generating predictions.

The application consists of the following components:

---

## 13.1 User Interface Layer

The interface collects patient information through:

* Number input fields
* Selection boxes
* Dropdown menus
* Prediction buttons

This ensures structured and validated user input.

---

## 13.2 Data Processing Layer

The input data undergoes:

* Numerical conversion
* Feature encoding
* Standardization using the trained scaler

The processed data is then forwarded to the machine learning model.

---

## 13.3 Prediction Layer

The trained model generates a prediction indicating whether the patient is likely to have heart disease.

Possible outcomes include:

```text
0 → No Heart Disease

1 → Heart Disease Detected
```

---

# 14. User Input Parameters

The application requires thirteen clinical attributes for prediction.

---

## Age

Represents the patient's age in years.

Example:

```text
45
60
72
```

---

## Sex

The gender of the patient.

Encoding:

```text
Male   = 1
Female = 0
```

---

## Chest Pain Type

Possible values:

```text
Typical Angina
Atypical Angina
Non-Anginal Pain
Asymptomatic
```

---

## Resting Blood Pressure

Measured in millimeters of mercury.

Example:

```text
120 mm Hg
140 mm Hg
```

---

## Cholesterol

Measured in milligrams per deciliter.

Example:

```text
220 mg/dl
250 mg/dl
```

---

## Fasting Blood Sugar

Indicates whether fasting blood sugar exceeds 120 mg/dl.

Possible values:

```text
Yes
No
```

---

## Resting ECG Results

Possible categories include:

```text
Normal

ST-T Wave Abnormality

Left Ventricular Hypertrophy
```

---

## Maximum Heart Rate

Represents the maximum heart rate achieved during exercise.

Example:

```text
150
180
```

---

## Exercise-Induced Angina

Possible values:

```text
Yes
No
```

---

## Oldpeak

Represents ST depression induced by exercise relative to rest.

Example:

```text
0.0
1.5
2.8
```

---

## Slope of ST Segment

Possible values:

```text
Upsloping

Flat

Downsloping
```

---

## Number of Major Vessels

Possible values:

```text
0
1
2
3
```

---

## Thalassemia

Possible categories:

```text
Normal

Fixed Defect

Reversible Defect
```

---

# 15. Prediction Workflow

The complete prediction pipeline implemented by the application is shown below:

```text
User Input
      │
      ▼
Feature Validation
      │
      ▼
Categorical Encoding
      │
      ▼
NumPy Array Construction
      │
      ▼
Feature Standardization
      │
      ▼
Machine Learning Model
      │
      ▼
Prediction Generation
      │
      ▼
Result Display
```

This workflow ensures consistency between training data and deployment data.

---

# 16. Installation Guide

The following steps describe the installation process.

---

## Clone the Repository

```bash
git clone https://github.com/USERNAME/Heart-Disease-Prediction.git
```

---

## Navigate to the Project Directory

```bash
cd Heart-Disease-Prediction
```

---

## Create a Virtual Environment

Windows:

```bash
python -m venv venv
```

---

## Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 17. Requirements

The project depends on the following libraries:

```text
streamlit
numpy
pandas
scikit-learn
matplotlib
jupyter
```

A recommended `requirements.txt` file is shown below:

```text
streamlit==1.46.1
numpy==2.0.2
pandas==2.3.1
scikit-learn==1.6.1
matplotlib==3.10.3
jupyter==1.1.1
```

---

# 18. Running the Application

To start the Streamlit application, execute:

```bash
streamlit run app.py
```

The application will launch in the default browser.

Typical output:

```text
Local URL: http://localhost:8501
```

Users can then enter patient information and generate predictions through the web interface.

---

# 19. Current Limitations

The present implementation has several limitations.

---

## Limited Dataset Size

The model is trained on a relatively small dataset, which may affect generalization to broader populations.

---

## Dependency on Historical Data

Predictions depend entirely on patterns learned from historical training data.

Unexpected patient characteristics may reduce prediction reliability.

---

## Absence of Clinical Validation

The application has not undergone medical or clinical validation and should not be used for professional diagnosis.

---

## Binary Classification

The model predicts only two outcomes:

```text
Heart Disease Present

Heart Disease Absent
```

It does not estimate disease severity or specific cardiovascular conditions.

---

# 20. Future Improvements

Several enhancements can be incorporated into future versions of the system.

---

## Advanced Machine Learning Models

Potential improvements include:

* XGBoost
* LightGBM
* CatBoost
* Deep Neural Networks

These models may improve predictive performance.

---

## Hyperparameter Optimization

Grid Search and Random Search techniques can be used to optimize model parameters.

---

## Explainable Artificial Intelligence

Interpretability techniques may be incorporated using:

```text
SHAP

LIME
```

This would provide explanations for individual predictions.

---

## Database Integration

Patient records and prediction histories can be stored using:

* SQLite
* MySQL
* PostgreSQL
* MongoDB

---

## Cloud Deployment

The application can be deployed using:

* Streamlit Community Cloud
* Docker
* AWS
* Google Cloud Platform
* Microsoft Azure

---

## Mobile Accessibility

Responsive web design or mobile applications could improve accessibility for healthcare practitioners.

---

# 21. Medical Disclaimer

This application is intended exclusively for educational, research, and demonstration purposes.

The predictions generated by the model should not be interpreted as professional medical advice, diagnosis, or treatment recommendations.

Healthcare decisions must always be made in consultation with qualified medical professionals.

The developers assume no responsibility for clinical decisions based on the outputs of this application.

---

# 22. Conclusion

The Heart Disease Prediction Application demonstrates the practical integration of machine learning techniques with modern web technologies to develop healthcare decision support systems.

The project incorporates data preprocessing, feature standardization, model training, model serialization, and interactive deployment using Streamlit.

Although the current implementation serves educational purposes, it provides a strong foundation for future work involving advanced predictive models, explainable artificial intelligence, and real-world healthcare applications.

The system highlights the potential of machine learning technologies in assisting medical professionals and supporting preventive healthcare initiatives.

---

# 23. References

Scikit-Learn Documentation:

https://scikit-learn.org/stable/

Streamlit Documentation:

https://docs.streamlit.io/

NumPy Documentation:

https://numpy.org/doc/

Pandas Documentation:

https://pandas.pydata.org/docs/

Matplotlib Documentation:

https://matplotlib.org/stable/

---

# 24. License

This project is intended for educational and research purposes.

Users are permitted to modify, extend, and adapt the implementation according to their requirements.

---

# 25. Author

Author: Pankaj

Project Title: Heart Disease Prediction Application

Technology Stack:

* Python
* Streamlit
* Scikit-Learn
* NumPy
* Pandas
* Matplotlib
* Jupyter Notebook
