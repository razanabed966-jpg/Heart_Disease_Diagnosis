🧠 Intelligent Disease Diagnosis and Management System Using Artificial Intelligence
## 📸 App Screenshots

### 🖥️ Main Interface
![Main Result](img1.png)

### 📊 Result Prediction Example
![Prediction Interface](img2.png)


📋 Overview

This project aims to develop an intelligent system capable of managing and diagnosing diseases by analyzing patients’ medical data, such as symptoms, test results, and medical history.
The system leverages Deep Learning techniques to detect patterns and predict possible diseases.
It also provides an API interface that allows doctors and nurses to input patient data and receive preliminary diagnoses and treatment recommendations quickly and accurately.


---

🎯 Objectives

Build a medical diagnosis model capable of analyzing patient data and producing reliable results.

Develop an API interface that enables doctors and nurses to interact with the system and input patient data.

Analyze medical data to uncover patterns that may indicate the presence of serious diseases.

Provide early alerts to healthcare professionals when significant changes occur in a patient’s condition.



---

🧩 Project Components

1. Medical Data Analysis

Data cleaning and handling missing values.

Exploring relationships between symptoms and disease factors using Pandas and Seaborn.



2. Intelligent Diagnostic Model

Implemented using Deep Learning algorithms for accurate disease prediction.

Utilized Neural Networks to improve model performance and diagnostic accuracy.



3. Flask API Development

Built using the Flask framework.

Provides endpoints for submitting patient data and retrieving predictions.





---

🧠 Dataset

The project uses the Heart Disease Dataset from Kaggle:
🔗 Heart Disease Dataset

This dataset includes important medical attributes such as:

Age

Gender

Blood pressure

Cholesterol level

Chest pain type

Heart test results



---

⚙️ Tools and Technologies

Category	Technologies

Programming Language	Python 🐍
Machine & Deep Learning	TensorFlow, Keras, scikit-learn
Data Analysis	Pandas, NumPy
Data Visualization	matplotlib, seaborn
API Development	Flask



---

🚀 Implementation Steps

1️⃣ Data Collection

The dataset was downloaded from Kaggle and prepared for preprocessing.


2️⃣ Data Preprocessing

Handled missing or inconsistent values.

Explored relationships and statistical patterns within the dataset.


3️⃣ Model Development

Trained a Deep Learning model on the medical dataset, using a training/testing split for validation.

Tuned hyperparameters such as learning rate, activation functions, and the number of layers to optimize accuracy.


4️⃣ Model Evaluation

Evaluated performance using metrics such as Accuracy, Precision, Recall, and F1-score.


5️⃣ API Development

Developed a Flask API with endpoints for interaction:

/predict → Accepts patient data and returns a diagnosis result.




---

🧪 How to Run (Corrected)

> This project uses Streamlit for the front-end interface. Follow the steps below.



1) Create & activate a virtual environment

Windows (CMD/PowerShell):

python -m venv venv
venv\Scripts\activate


2) Install dependencies

pip install -r requirements.txt

3) Run the front-end (Streamlit)

streamlit run app.py


Then open your browser and go to:
👉 http://127.0.0.1:5000


---

📊 Results

The Deep Learning model achieved high accuracy in predicting disease presence using the provided medical data.
Results were visualized through plots and charts showing key relationships and influential factors in disease prediction.


---

🔍 Statistical Analysis

Relationships were analyzed between variables such as age, chest pain type, cholesterol level, and disease presence.

These insights highlight the most influential features contributing to the diagnostic model’s decisions.



---

🛡️ Conclusion

This project demonstrates the potential of AI-driven healthcare systems to assist doctors in diagnosing diseases more efficiently and accurately.
By supporting medical decisions with intelligent data analysis, it contributes to better healthcare quality and reduced diagnostic errors.
