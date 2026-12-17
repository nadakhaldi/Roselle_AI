# Roselle_AI — Breast Cancer Detection Using Machine Learning
## Project Report — Draft for Technical Review

> **Status:** Initial draft prepared from the current repository. This document must be checked against the running application and final project files before submission. Replace all bracketed placeholders and add genuine screenshots / measured evaluation results where indicated.

---

# Title Page

**[UNIVERSITY LOGO — University of Mohamed Khider, Biskra]**

**University of Mohamed Khider – Biskra**  
**Faculty:** [Insert official faculty name]  
**Department:** [Insert official department name]  
**Speciality:** Software Engineering  
**Academic Year:** 2026–2027

<br>

# Roselle_AI
## Breast Cancer Detection Using Machine Learning

**Project Report**  
Submitted in partial fulfillment of the requirements of the module:

**Fundamentals of Artificial Intelligence (FIA)**

**Prepared by:** Nada Khaldi  
**Supervised / Instructed by:** Mr. Abdelali Adel

[Insert submission date]

---

# Abstract

Roselle_AI is an educational web application that demonstrates how a supervised machine-learning classification model can be integrated into a web-based system. The application uses numerical features from the Breast Cancer Wisconsin dataset, available through Scikit-learn, to estimate whether a tumor sample belongs to the benign or malignant class.

The final model uses ten selected mean features from the original thirty features. The data is divided into training and testing subsets. A machine-learning pipeline combines feature standardization with Logistic Regression. The trained model is saved and later loaded by a Flask backend, allowing the web application to make predictions without retraining the model for every request.

The frontend is built with HTML, CSS, and JavaScript. Users navigate through the application, enter ten measurements using a step-by-step slider interface, and submit them to a Flask API. The backend validates the values, prepares the input as a Pandas DataFrame, obtains class probabilities from the trained model, applies a decision threshold, and returns the prediction to the frontend.

This project is intended for learning and demonstration. It is not clinically validated and must not be used as a medical diagnostic system.

**Keywords:** Machine Learning, Supervised Learning, Binary Classification, Logistic Regression, Breast Cancer Wisconsin Dataset, Scikit-learn, StandardScaler, Flask, Python, Web Application.

---

# Table of Contents

1. General Introduction
2. Project Context and Problem Statement
3. Project Objectives and Scope
4. Dataset Description
5. Machine-Learning Methodology
6. Model Training and Evaluation
7. Model Persistence and Metadata
8. System Design and Architecture
9. Web Application Implementation
10. Technologies and Tools
11. Testing and Results
12. Limitations and Ethical Considerations
13. Possible Improvements
14. General Conclusion
15. References
16. Appendices

---

# Chapter 1 — General Introduction

## 1.1 Background

Artificial Intelligence and Machine Learning are increasingly used to analyze data and identify patterns that may be difficult to detect manually. In healthcare-related research, machine-learning techniques can be studied to understand how numerical measurements may be associated with different classes.

Breast cancer is an important medical research area. This project focuses on a small educational example: using a publicly available dataset to train a binary classification model that distinguishes between two labels, Benign and Malignant.

The purpose is not to make medical decisions. Instead, the project demonstrates the complete workflow of a machine-learning application, from loading and preparing data to training a model and connecting it to a web interface.

## 1.2 Project Overview

Roselle_AI is a web application called **Breast Cancer Detection Using Machine Learning**. It accepts ten numerical measurements describing a tumor sample and sends them to a trained Logistic Regression model.

The model estimates the probability of the Benign class. A decision threshold is then applied to produce the displayed class label.

The project combines two main parts:

- **Machine-learning component:** dataset loading, feature selection, preprocessing, model training, evaluation, and saving.
- **Web application component:** user interface, backend API, input validation, prediction, and result presentation.

## 1.3 Problem Statement

The project addresses the following educational problem:

**How can a supervised machine-learning classification model be trained on numerical tumor data and integrated into a web application that accepts user inputs and displays a prediction?**

The work involves preparing a dataset, selecting input features, training a classifier, evaluating its behavior, and developing a communication path between the frontend and the model.

## 1.4 Project Objectives

The main objectives are:

1. Understand and use a real-world tabular dataset.
2. Explore the relationship between numerical features and class labels.
3. Select a subset of features for the final model.
4. Apply preprocessing to numerical data.
5. Train a Logistic Regression classifier.
6. evaluate the model using a separate test subset and a confusion matrix.
7. Study how a decision threshold affects classification behavior.
8. Save the trained model for later use.
9. Build a web interface connected to the model through Flask.
10. Present prediction probabilities and a classification result.

## 1.5 Project Scope

The final application uses ten mean features and a previously trained model. It is a demonstration of a machine-learning workflow and a web integration process. It does not provide a clinical diagnosis, does not replace medical professionals, and has not been validated for real patient care.

---

# Chapter 2 — Dataset Description

## 2.1 Dataset Source

The project uses the **Breast Cancer Wisconsin dataset** loaded from Scikit-learn through:

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
```

The dataset is loaded locally from the Scikit-learn library; the application does not collect medical records from users or connect to a hospital database.

## 2.2 Dataset Structure

The dataset contains:

- **569 samples**
- **30 numerical input features**
- **2 target classes**

Each sample represents one observation, described by numerical measurements. The target indicates the class associated with that observation.

The target encoding used by this Scikit-learn dataset is:

| Target value | Class |
|---|---|
| 0 | Malignant |
| 1 | Benign |

This encoding is important because the model's probability output follows the class order used during training.

## 2.3 Meaning of Features and Target

A **feature** is an input variable that describes an observation. In this project, features are numerical measurements of cell-nucleus characteristics.

The **target** is the output class that the model learns to predict.

In the code:

```python
df = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
```

- `df` stores the input measurements in a Pandas DataFrame.
- `y` stores the target labels.

## 2.4 The Ten Selected Features

Although the original dataset contains thirty features, the final model uses ten selected features. They are all mean measurements:

| Feature | General description |
|---|---|
| Mean radius | Average distance from the center of the cell nucleus to its edge. |
| Mean perimeter | Average length around the nucleus boundary. |
| Mean area | Average area enclosed by the nucleus boundary. |
| Mean compactness | Describes how compact the nucleus shape is. |
| Mean concavity | Describes the severity of inward curves along the boundary. |
| Mean concave points | Describes the number/measure of inward-curving boundary points. |
| Mean symmetry | Describes the symmetry of the nucleus. |
| Mean fractal dimension | Describes the complexity of the nucleus boundary. |
| Mean texture | Describes variation in grayscale values. |
| Mean smoothness | Describes local variation in radius lengths along the boundary. |

The exact feature list is defined in `train_final.py` and saved in `model_info.json`.

## 2.5 Why Use Ten Features?

The final application is designed around ten input measurements. Selecting ten features reduces the number of values required from the user and ensures that the model and web interface use the same input variables.

The report should not claim that these ten features are statistically optimal unless a feature-selection experiment or comparison is added to the project.

---

# Chapter 3 — Machine-Learning Methodology

## 3.1 Type of Learning

The project uses **Supervised Learning**.

In supervised learning, the training data contains input examples and their known target labels. The algorithm learns a relationship between the inputs and the labels. It can then use this learned relationship to predict labels for new inputs.

The project is a **Binary Classification** problem because there are two possible output classes:

- Benign
- Malignant

## 3.2 Logistic Regression

The final model uses **Logistic Regression**, implemented through Scikit-learn.

Despite the word “Regression” in its name, Logistic Regression is commonly used as a classification algorithm. It is suitable for binary classification and can estimate probabilities for the possible classes.

### 3.2.1 Basic Principle

During training, the algorithm learns coefficients associated with the input features. For an input vector (x), it first calculates a linear score:

[
z = w_0 + w_1x_1 + w_2x_2 + cdots + w_nx_n
]

where:

- (x_1, x_2, ldots, x_n) are input features.
- (w_1, w_2, ldots, w_n) are learned coefficients.
- (w_0) is the intercept.

The score is then passed through the **Sigmoid Function**:

[
sigma(z)=rac{1}{1+e^{-z}}
]

The sigmoid function maps the score to a value between 0 and 1. This value can be interpreted as the estimated probability of the positive class, given the model and its training data.

In this project, the positive class is class 1, which represents **Benign**.

### 3.2.2 Why Logistic Regression?

Logistic Regression was selected because:

- It is suitable for binary classification.
- It is relatively simple to implement and explain.
- It is computationally efficient for a dataset of this size.
- It provides class-probability estimates through `predict_proba()`.
- It offers a useful baseline for a supervised classification task.

The project does not establish that Logistic Regression is superior to every other algorithm. A comparison with other classifiers would be needed to support such a conclusion.

## 3.3 Feature Selection in the Final Model

The final feature names are stored in the `FEATURES` list in `train_final.py`.

The model input is selected using:

```python
X = df[FEATURES]
```

This ensures that the model is trained using the selected ten columns rather than all thirty original columns.

## 3.4 Train-Test Split

The data is divided using Scikit-learn's `train_test_split`:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

The split uses:

- 80% for training: 455 samples.
- 20% for testing: 114 samples.
- `random_state=42` to make the split reproducible.

The training subset is used to fit the model. The test subset is kept separate during fitting and is used to examine model predictions on held-out data.

## 3.5 Feature Standardization with StandardScaler

The selected features have different numerical scales. For example, area values can be much larger than smoothness values.

The project uses Scikit-learn's `StandardScaler` to standardize the features. Standardization transforms each feature using the mean and standard deviation calculated from the training data:

[
z = rac{x-mu}{s}
]

where:

- (x) is the original feature value.
- (mu) is the training-set mean.
- (s) is the training-set standard deviation.

This places features on comparable scales and can help optimization algorithms such as Logistic Regression.

## 3.6 Pipeline

The final model combines StandardScaler and Logistic Regression using a Scikit-learn Pipeline:

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=10000)
)
```

A Pipeline connects preprocessing and model-training steps into one object.

When `fit(X_train, y_train)` is called:

1. StandardScaler learns the scaling parameters from the training features and transforms them.
2. Logistic Regression is trained using the transformed training data.

When the pipeline later receives new data for prediction, it applies the same fitted scaling transformation before passing the data to Logistic Regression.

This also helps keep preprocessing consistent between training and prediction.

## 3.7 Model Training

The final training operation is:

```python
model.fit(X_train, y_train)
```

The `fit()` method learns the model parameters from the training data.

The parameter `max_iter=10000` sets the maximum number of iterations allowed for the Logistic Regression solver. It is a maximum limit, not a statement that the solver necessarily uses all 10,000 iterations.

---

# Chapter 4 — Model Evaluation and Decision Threshold

## 4.1 Prediction Probabilities

The final application uses:

```python
model.predict_proba(row)
```

The `predict_proba()` method returns estimated probabilities for the model classes. Because the dataset classes are encoded as 0 = Malignant and 1 = Benign, the second probability corresponds to the Benign class.

The backend extracts it using:

```python
p_benign = float(model.predict_proba(row)[0][1])
```

The expression `[0][1]` selects the first input row and then the probability associated with class 1.

## 4.2 Decision Threshold

The final model uses:

```python
THRESHOLD = 0.65
```

The application classifies the input using the probability of the Benign class:

```python
label = "Benign" if p_benign >= THRESHOLD else "Malignant"
```

Therefore:

- If (P(Benign) geq 0.65), the displayed label is Benign.
- If (P(Benign) < 0.65), the displayed label is Malignant.

For example:

- If the estimated Benign probability is 0.80, the rule returns Benign.
- If the estimated Benign probability is 0.55, the rule returns Malignant.

The threshold is a decision rule used by this educational application. It is not a medically validated threshold.

## 4.3 Threshold Experiments in the Initial Training Script

The repository also contains an earlier experiment in `train.py`. That script uses all thirty original features and tests several threshold values:

[
0.5,;0.6,;0.7,;0.8,;0.9
]

It examines Recall for the Malignant class and counts missed malignant cases and false alarms.

This initial experiment should be distinguished from the final training script, `train_final.py`, which uses ten selected features, StandardScaler, a Pipeline, and a threshold of 0.65.

## 4.4 Confusion Matrix

A confusion matrix compares actual classes with predicted classes.

For a binary classification task, it contains:

- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)

The meaning of positive and negative depends on which class is treated as positive. In the initial experiment, Recall is explicitly calculated for Malignant using `pos_label=0`.

A confusion matrix helps identify the types of classification errors, not only the total number of correct predictions.

The final training script prints a confusion matrix after applying the 0.65 threshold:

```python
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= THRESHOLD).astype(int)
print(confusion_matrix(y_test, pred))
```

**Important reporting note:** The repository code prints the confusion matrix when the script runs, but this draft does not insert numerical evaluation values because the output has not been captured here. Add the actual output from a verified run before claiming specific performance.

## 4.5 Evaluation Metrics

The initial training script imports and uses:

- **Accuracy:** proportion of all predictions that are correct.
- **Recall:** proportion of actual examples of a chosen class that are correctly identified.
- **Confusion Matrix:** table comparing actual and predicted labels.

For the Malignant class, Recall is calculated with `pos_label=0` in `train.py`.

No unverified accuracy, precision, F1-score, or other numerical performance result should be included in the final report. If additional metrics are calculated, describe the exact script, feature set, threshold, and test split used.

---

# Chapter 5 — Saving the Trained Model

## 5.1 Model Persistence

After training, the final script saves the complete pipeline using Joblib:

```python
joblib.dump(model, "model.pkl")
```

The saved object includes the fitted preprocessing step and the trained Logistic Regression estimator.

This allows the Flask application to load the already-trained model rather than repeating the training process for every prediction request.

## 5.2 Model Metadata

The final script also creates `model_info.json`. It stores:

- The ten selected feature names.
- The decision threshold.
- The minimum and maximum values observed for each selected feature in the dataset.

The backend loads this information to determine the expected feature names, use the configured threshold, and check whether submitted values fall outside the recorded feature ranges.

These range checks are warnings/information about the input values; they do not establish clinical validity.

---

# Chapter 6 — System Design and Architecture

## 6.1 General Architecture

Roselle_AI follows a simple client-server architecture:

1. The frontend displays the user interface.
2. JavaScript collects the ten feature values.
3. JavaScript sends a request to the Flask backend.
4. Flask validates and prepares the submitted data.
5. The trained model calculates class probabilities.
6. Flask returns a JSON response.
7. JavaScript displays the prediction result.

**Suggested architecture diagram:**

```text
+---------------------------+
|       User / Browser      |
|   HTML + CSS + JavaScript |
+-------------+-------------+
              |
              | HTTP request (JSON)
              v
+---------------------------+
|       Flask Backend       |
|       app.py              |
|  Input validation / API   |
+-------------+-------------+
              |
              | Feature DataFrame
              v
+---------------------------+
|       Trained Pipeline    |
|       StandardScaler      |
|            +              |
|      Logistic Regression |
+-------------+-------------+
              |
              | Probabilities
              v
+---------------------------+
|      Flask JSON Response  |
+-------------+-------------+
              |
              v
+---------------------------+
|  Frontend displays result |
+---------------------------+
```

## 6.2 Backend Routes

The Flask application defines three main routes:

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Renders the main HTML page. |
| `/api/info` | GET | Returns model metadata, including features, threshold, and ranges. |
| `/api/predict` | POST | Receives submitted values and returns a prediction. |

## 6.3 Prediction Request

The frontend sends a JSON object containing the ten feature values to `/api/predict`.

The backend obtains the request body using:

```python
data = request.get_json()
```

It then converts the required values to floating-point numbers:

```python
values = {name: float(data[name]) for name in FEATURES}
```

If a required field is missing or a value cannot be converted, the backend returns an error response with HTTP status code 400.

The validated values are then converted into a one-row Pandas DataFrame:

```python
row = pd.DataFrame([values])
```

This DataFrame is passed to the saved model pipeline.

## 6.4 Prediction Response

The backend returns a JSON response containing:

- Predicted label.
- Benign probability as a percentage.
- Malignant probability as a percentage.
- Decision threshold.
- Names of values outside the recorded feature ranges.

The probabilities are calculated as:

[
P(Malignant)=1-P(Benign)
]

The application rounds the displayed probabilities to one decimal place.

---

# Chapter 7 — Web Application Implementation

## 7.1 Frontend

The frontend is implemented with:

- **HTML:** page structure and interface elements.
- **CSS:** layout, colors, typography, spacing, responsive styling, and visual components.
- **JavaScript:** navigation, input handling, API requests, theme switching, and result updates.

The application contains Home, Predict, Result, and About views. The navigation menu provides access to the main sections.

## 7.2 Home Page

The Home page introduces Roselle_AI and presents the purpose of the application. It includes navigation actions that allow the user to start a prediction or explore project information.

## 7.3 Prediction Interface

The Predict interface guides the user through ten tumor measurements using a step-by-step slider wizard.

For each feature, the interface displays:

- Feature name.
- Short description.
- Slider for selecting a numerical value.
- Current selected value.
- Minimum and maximum limits.

The feature limits are loaded from the backend metadata endpoint when available. This helps the interface use the ranges stored with the trained model.

## 7.4 JavaScript and API Communication

The JavaScript file manages the selected values and communicates with Flask using the Fetch API.

The prediction request uses:

- URL: `/api/predict`
- Method: `POST`
- Content type: `application/json`
- Body: JSON object containing the ten feature values.

When the request succeeds, JavaScript receives the JSON result and updates the Result view.

The script also requests `/api/info` to obtain model metadata and check whether the backend is available.

## 7.5 Result Page

The result view presents:

- Predicted class.
- Probability of Benign.
- Probability of Malignant.
- Decision threshold.
- A visual summary of the result.

The user can also restart the prediction process.

The frontend includes an option to download a simple text summary of the entered measurements and the latest result. This is a user-facing summary, not a medical report.

## 7.6 Visual Design

The interface uses a visual identity based on burgundy/plum, pink, rose, and light backgrounds. The design aims to create a consistent identity across the sidebar, navigation, buttons, cards, and result elements.

The application also includes a light/dark theme control and responsive layout rules for different screen sizes.

---

# Chapter 8 — Technologies and Tools

| Technology | Role in the project |
|---|---|
| Python | Main programming language for model training and backend logic. |
| Scikit-learn | Dataset loading, splitting, preprocessing, Logistic Regression, and evaluation. |
| Pandas | Organizing numerical data in DataFrames. |
| Flask | Backend web framework and API routes. |
| HTML | Structure of the web pages. |
| CSS | Visual design and responsive layout. |
| JavaScript | User interaction and communication with the Flask API. |
| Joblib | Saving and loading the trained model pipeline. |
| JSON | Storing model metadata and exchanging API data. |
| Gunicorn | WSGI server used to run the Flask application in deployment. |
| Render | Hosting platform used for the deployed web application. |
| Git and GitHub | Version control and source-code hosting. |

## 8.1 Local Execution

The repository includes a `requirements.txt` file containing the Python dependencies.

A typical local setup is:

```bash
git clone https://github.com/nadakhaldi/Roselle_AI.git
cd Roselle_AI
pip install -r requirements.txt
python app.py
```

Then open:

```text
http://127.0.0.1:5000/
```

The application must be opened through the Flask server so that its API routes work correctly.

## 8.2 Deployment

The repository includes a Render configuration file, `render.yaml`, which specifies the Python web service, dependency installation command, Gunicorn start command, and Python version.

The deployed application is available at:

**Live application:** https://roselle-ai-3mi3.onrender.com/

**Source code:** https://github.com/nadakhaldi/Roselle_AI

---

# Chapter 9 — Testing and Results

## 9.1 Tests to Document

The final report should document tests that have actually been performed. Suggested test cases include:

| Test | Expected behavior |
|---|---|
| Open the Home page | Main application interface is displayed. |
| Open the Predict page | Ten feature steps are available. |
| Move a feature slider | The displayed value changes. |
| Navigate between steps | Previous and next feature navigation works. |
| Submit valid values | Backend returns a prediction response. |
| Submit missing or invalid values to the API | Backend returns an error response with status 400. |
| Open the About page | Project information is displayed. |
| Check backend status | Frontend indicates whether the model API is available. |
| Download the result summary | A text summary is generated by the frontend. |

## 9.2 Model Evaluation Results

**Insert the actual output from a run of `train_final.py` here.**

The final training script calculates probabilities on the test set, applies the threshold of 0.65, and prints a confusion matrix.

Do not insert example numbers as if they were real results. If the evaluation is repeated, record:

- The script used.
- The feature set.
- The train-test split.
- The threshold.
- The resulting confusion matrix.
- Any metrics calculated from that same run.

## 9.3 Screenshots

Add genuine screenshots from the running application:

- **Figure 1:** Home page.
- **Figure 2:** Prediction interface.
- **Figure 3:** Feature input step.
- **Figure 4:** Prediction result.
- **Figure 5:** About page.
- **Figure 6:** Example of the application on a smaller screen, if tested.

Each figure should have a number and a short caption. Do not use mockups as evidence of a feature that has not been implemented.

---

# Chapter 10 — Limitations and Ethical Considerations

The project has several important limitations:

1. It uses a public educational dataset rather than data collected from a clinical environment.
2. The model uses only ten selected mean features from the original thirty features.
3. The threshold of 0.65 is an experimental application setting, not a clinically approved decision threshold.
4. The application has not been validated for clinical use.
5. The predictions depend on the quality and representativeness of the training data.
6. Values entered manually by a user may not represent real laboratory measurements.
7. A prediction probability is a model estimate, not a guarantee about an individual's medical condition.

For these reasons, Roselle_AI must be described as an educational demonstration only. It must not be presented as a replacement for a doctor, medical examination, or professional diagnosis.

---

# Chapter 11 — Possible Improvements

Possible future improvements include:

- Compare Logistic Regression with other classification algorithms using the same data split and evaluation methodology.
- Report additional evaluation metrics, such as precision, F1-score, and ROC-AUC, when calculated correctly.
- Perform cross-validation to study model stability.
- Investigate feature selection methods and justify the selected ten features experimentally.
- Improve input validation and provide clearer guidance for entering measurements.
- Add automated tests for backend routes and prediction behavior.
- Improve accessibility and usability of the interface.
- Add a more detailed model evaluation page.
- Document model limitations and data provenance more thoroughly.

These are proposed improvements, not features that are already implemented.

---

# General Conclusion

Roselle_AI demonstrates a complete introductory workflow for integrating Machine Learning into a web application.

The project begins with the Breast Cancer Wisconsin dataset, which is loaded through Scikit-learn. Ten mean features are selected from the original thirty. The data is divided into training and testing subsets, standardized using StandardScaler, and used to train a Logistic Regression classifier within a Pipeline.

The final model estimates the probability of the Benign class. A threshold of 0.65 is applied to obtain the displayed classification. The trained pipeline is saved using Joblib, while the feature list, threshold, and observed feature ranges are stored in a JSON metadata file.

A Flask backend loads the saved model and exposes API routes. The frontend, developed with HTML, CSS, and JavaScript, allows users to enter the ten measurements, sends them to the backend, and displays the returned prediction.

Beyond the technical result, the project provided practical experience in data preparation, supervised learning, classification, model evaluation, backend development, frontend integration, and deployment.

The application remains an educational project and is not intended for clinical diagnosis.

---

# References

1. Scikit-learn, **Breast Cancer Wisconsin Dataset — load_breast_cancer**: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
2. Scikit-learn, **LogisticRegression**: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
3. Scikit-learn, **StandardScaler**: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
4. Scikit-learn, **train_test_split**: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
5. Scikit-learn, **Pipeline**: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
6. Flask Documentation: https://flask.palletsprojects.com/
7. Pandas Documentation: https://pandas.pydata.org/docs/
8. Joblib Documentation: https://joblib.readthedocs.io/
9. Project source code: https://github.com/nadakhaldi/Roselle_AI

---

# Appendices

## Appendix A — Important Project Files

| File | Purpose |
|---|---|
| `explore.py` | Initial dataset exploration: displays sample rows, dataset shape, and target counts. |
| `train.py` | Earlier experiment using all thirty features, evaluation metrics, and threshold comparisons. |
| `train_final.py` | Final training script using ten selected features, StandardScaler, Logistic Regression, threshold 0.65, and model saving. |
| `app.py` | Flask backend, metadata loading, API routes, input validation, and prediction. |
| `model.pkl` | Saved trained model pipeline. |
| `model_info.json` | Feature list, threshold, and feature ranges. |
| `templates/index.html` | Main HTML interface. |
| `static/css/style.css` | Application styles. |
| `static/js/script.js` | Frontend interaction and API communication. |
| `requirements.txt` | Python dependencies. |
| `render.yaml` | Render deployment configuration. |

## Appendix B — Important Code Operations

| Operation | Meaning |
|---|---|
| `load_breast_cancer()` | Loads the dataset from Scikit-learn. |
| `train_test_split()` | Splits the data into training and testing subsets. |
| `StandardScaler()` | Standardizes numerical features. |
| `make_pipeline()` | Combines preprocessing and the classifier. |
| `model.fit()` | Trains the pipeline. |
| `model.predict_proba()` | Calculates class probabilities. |
| `confusion_matrix()` | Compares actual and predicted classes. |
| `joblib.dump()` | Saves the trained model. |
| `joblib.load()` | Loads the saved model. |
| `request.get_json()` | Reads JSON data sent to a Flask route. |
| `jsonify()` | Returns a JSON response from Flask. |

## Appendix C — Items to Complete Before Submission

- [ ] Confirm the official university, faculty, and department names.
- [ ] Confirm the academic year and submission date.
- [ ] Add the official university logo and the Roselle_AI logo.
- [ ] Add genuine screenshots of the running application.
- [ ] Run `train_final.py` and insert the actual confusion matrix.
- [ ] Verify whether additional metrics should be reported.
- [ ] Ask the project author to review all implementation details against the complete repository.
- [ ] Proofread the final report and compile the LaTeX version.
