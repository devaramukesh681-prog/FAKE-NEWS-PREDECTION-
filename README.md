# Fake News Prediction using Machine Learning

## Project Overview
This project is a Machine Learning-based Fake News Prediction System developed using Python. It classifies news articles as either **Fake** or **Real** using Natural Language Processing (NLP) and Logistic Regression.

## Features
- Data preprocessing and cleaning
- Text vectorization using TF-IDF
- Fake and real news classification
- Logistic Regression model
- High prediction accuracy (approximately 90–95%)
- User input prediction

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Natural Language Processing (NLP)
- TF-IDF Vectorizer

## Project Workflow
1. Load the dataset.
2. Clean and preprocess the text data.
3. Convert text into numerical features using TF-IDF.
4. Split the dataset into training and testing sets.
5. Train the Logistic Regression model.
6. Evaluate the model using Accuracy, Precision, Recall, and F1-Score.
7. Predict whether a news article is Fake or Real.

## Libraries Used

```python
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
```

## Results
- **Model:** Logistic Regression
- **Accuracy:** Approximately 90–95%
- **Evaluation Metrics:**
  - Accuracy
  - Precision
  - Recall
  - F1-Score

## Future Enhancements
- Deploy the model using Flask or Streamlit.
- Improve performance using advanced deep learning models.
- Integrate real-time news verification APIs.
- Build a user-friendly web interface.
