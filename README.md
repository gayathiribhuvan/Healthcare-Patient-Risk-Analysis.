# 🏥 Healthcare Patient Risk Analysis

## 📌 Overview

This project focuses on analyzing healthcare patient data to predict test results and generate AI-based medical recommendations.
It demonstrates a complete machine learning pipeline including data preprocessing, exploratory data analysis (EDA), model building, anomaly detection, and AI-style recommendation generation.

---

## 🎯 Objectives

* Perform data cleaning and exploratory data analysis
* Build machine learning models to predict patient test results
* Detect anomalies in billing data
* Generate AI-based doctor recommendations

---

## 📂 Dataset Description

The dataset contains healthcare-related information of patients, including demographic details, medical conditions, hospital data, and billing information.

### Key Attributes

* Name – Patient name (removed during preprocessing)
* Age – Age of the patient
* Gender – Male/Female
* Blood Type – Patient's blood group
* Medical Condition – Disease or health condition
* Date of Admission – Hospital admission date
* Doctor – Attending doctor (removed during preprocessing)
* Hospital – Hospital name (removed during preprocessing)
* Insurance Provider – Insurance details
* Billing Amount – Cost of treatment
* Room Number – Assigned hospital room
* Admission Type – Type of admission
* Discharge Date – Discharge date (removed during preprocessing)
* Medication – Prescribed medication
* Test Results – Target variable (Normal, Abnormal, Inconclusive)

---

## 🧹 Data Preprocessing

* Removed irrelevant columns (Name, Doctor, Hospital, dates)
* Checked and removed duplicate records
* Verified absence of missing values
* Encoded categorical features using Label Encoding
* Performed outlier detection using IQR method

---

## 📊 Task 1: Exploratory Data Analysis

* Analyzed distributions of Age, Billing Amount, and Room Number
* Visualized frequency of:

  * Medical Condition
  * Admission Type
  * Medication
* Observed that the dataset is well-balanced with no major outliers

---

## 🤖 Task 2: Supervised Learning

### Model Comparison

The following models were implemented:

* Logistic Regression
* Random Forest
* Bagging Classifier

Logistic Regression performed poorly due to lack of linear relationships.
Random Forest and Bagging performed better.

### Final Model Selection

Bagging Classifier was selected as the final model as it achieved the highest accuracy.

### Performance

* Accuracy ≈ 43% (above random baseline for 3-class classification)
* Evaluated using:

  * Classification Report
  * Confusion Matrix

### Insight

The moderate accuracy indicates overlapping patterns in the dataset, making classification challenging.

---

## ⚠️ Task 3: Anomaly Detection

### Methodology

Used Interquartile Range (IQR) method to detect anomalies in billing amounts.

### Result

No significant anomalies were detected.

### Interpretation

This indicates that billing values are consistently distributed without extreme deviations.

---

## 🧠 Task 4: AI Doctor Recommendation

### Objective

Generate doctor-style recommendations based on predicted results and patient attributes.

### Methodology

A rule-based system was implemented to simulate AI-generated recommendations using:

* Predicted test result
* Age
* Medical condition
* Medication

### Sample Output

Predicted Result: Abnormal

Doctor’s Recommendation:
Patient shows abnormal results related to Obesity. Immediate medical attention is recommended. Continue prescribed medication and consult a specialist.

### Insight

This demonstrates how machine learning predictions can be transformed into actionable healthcare advice.

---

## 🛠️ Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* Streamlit (for UI)
* AWS EC2 (for Deployment)

---

## ▶️ Setup and Run (Local)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model (if needed):**
   ```bash
   python export_model.py
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

---

## 🚀 AWS EC2 Deployment Guide

To host this as a service on AWS:

1. **Launch an EC2 Instance:**
   - Choose **Ubuntu** or **Amazon Linux 2**.
   - Instance type: **t2.micro** (Free Tier eligible).
   - In **Security Groups**, add a rule to allow **Custom TCP** on port **8501** (My IP or Anywhere).

2. **Connect to your instance (via SSH).**

3. **Install Requirements:**
   ```bash
   sudo apt update
   sudo apt install python3-pip -y
   git clone <YOUR_REPO_URL>
   cd Healthcare-Patient-Risk-Analysis
   pip install -r requirements.txt
   ```

4. **Launch the Service:**
   ```bash
   streamlit run app.py --server.port 8501 --server.address 0.0.0.0
   ```

5. **Access the App:** 
   - Open your browser and go to `http://<EC2-PUBLIC-IP>:8501`.
