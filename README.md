# Fake News Detection using Naive Bayes

## 📌 Project Overview

This project demonstrates how to build a **Fake News Detection** model using **Machine Learning** in Python. The model uses the **Multinomial Naive Bayes** algorithm with **TF-IDF Vectorization** to classify news articles as **Real** or **Fake**.

---

## 🎯 Objective

The objective of this project is to:

* Load a fake news dataset.
* Preprocess the text data.
* Convert text into numerical features using TF-IDF.
* Train a Multinomial Naive Bayes classifier.
* Predict whether a news article is real or fake.
* Evaluate the model using accuracy and classification metrics.

---

## 📂 Dataset

The dataset contains two columns:

| Column  | Description                            |
| ------- | -------------------------------------- |
| `text`  | News article or headline               |
| `label` | News category (`0 = Real`, `1 = Fake`) |

Example:

| text                                      | label |
| ----------------------------------------- | ----- |
| Government announces new education policy | 0     |
| Aliens open a supermarket on the Moon     | 1     |

---

## 🛠 Technologies Used

* Python
* Pandas
* Scikit-learn
* TF-IDF Vectorizer
* Multinomial Naive Bayes

---

## 📚 Required Libraries

Install the required libraries before running the project:

```bash
pip install pandas scikit-learn
```

---

## 🚀 Project Workflow

1. Import required libraries.
2. Load the dataset.
3. Display the dataset.
4. Separate features (`text`) and target (`label`).
5. Split the dataset into training and testing sets.
6. Convert text into TF-IDF features.
7. Train the Naive Bayes model.
8. Predict the test data.
9. Evaluate the model using Accuracy Score and Classification Report.

---

## 📊 Model Evaluation

The model is evaluated using:

* Accuracy Score
* Precision
* Recall
* F1-Score
* Classification Report

---

## 📁 Project Structure

```
Fake-News-Detection/
│
├── fake_news.csv
├── fake_news_detection.py
├── README.md
└── requirements.txt
```

---

## ▶️ How to Run

1. Clone or download the project.
2. Place `fake_news.csv` in the project folder.
3. Open a terminal in the project directory.
4. Run:

```bash
python fake_news_detection.py
```

---

## 📈 Expected Output

```
Dataset Sample:
                                                text  label
0  Breaking: Scientists discover water on Mars ...      0
1  Celebrity adopts 1000 aliens from the Moon        1

Accuracy: 0.90

Classification Report:
              precision    recall    f1-score   support
```

*The accuracy may vary depending on the dataset size and content.*

---

## 🔮 Future Improvements

* Use a larger real-world fake news dataset.
* Perform text cleaning (stopword removal, stemming, lemmatization).
* Compare Naive Bayes with Logistic Regression, Random Forest, and Support Vector Machine (SVM).
* Build a web application using Flask or Streamlit for live fake news prediction.

---

## 👨‍💻 Author

**Muhammad Suffiyan Rafi**

BS Computer Science (Hons.)

GitHub: https://github.com/SufyanCh632
