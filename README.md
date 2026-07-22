# Child Media and Aggression Risk App

A machine learning and Streamlit project that explores how media consumption patterns, mood changes, age, and gender relate to aggression-risk indicators in young people.

The project uses structured survey-style variables rather than text-based NLP features.

> **Disclaimer:** This project was developed for educational and portfolio purposes. It is not a psychological assessment or medical diagnosis tool and must not replace professional evaluation.

## Project Overview

The application estimates a presentation-oriented aggression-risk score using inputs such as:

- Computer and gaming usage
- General internet usage
- Action content exposure
- War-related content exposure
- Horror content exposure
- Thriller content exposure
- Mood swings
- Gender
- Age

The final model is loaded into a Streamlit interface that presents the estimated risk in multiple display categories.

## Important Clarification

Despite the repository's previous name, this project is not a Natural Language Processing project.

It does not use:

- Text tokenization
- TF-IDF
- Word embeddings
- Sentiment analysis
- Text classification

Instead, it uses structured numerical and categorical variables with a Gradient Boosting classification model.

## Main Features

- Survey-style data preparation
- Binary target creation
- Real and synthetic data integration
- Gradient Boosting classification
- Saved model artifact for inference
- Cross-validation and classification metrics
- Streamlit-based interactive interface
- Turkish-language application
- Probability-based risk presentation

## Application Inputs

The Streamlit application collects:

- Computer or gaming usage score
- Internet usage score
- Action content score
- War-film exposure score
- Horror-content score
- Thriller-content score
- Mood-swings score
- Gender
- Age

Most behavioral inputs are evaluated on a scale from 1 to 5.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn
- Jupyter Notebook

## Model

The project uses:

```text
GradientBoostingClassifier
```

The training workflow combines available survey records with rule-generated synthetic samples.

Because part of the training and testing process relies on manually defined rules, reported results should not be interpreted as independent real-world validation.

## Repository Structure

```text
child-media-aggression-risk-app/
├── app.py
├── train_model.py
├── evaluate_model.py
├── evaluate_synthetic_rules.py
├── data_preparation_and_modeling.ipynb
├── cleaned_data.csv
├── model.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/betul-bostan/child-media-aggression-risk-app.git
cd child-media-aggression-risk-app
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run app.py
```

## Training the Model

Before running the training script, verify that the dataset filename used inside the script matches the CSV file in the repository.

Then run:

```bash
python train_model.py
```

This generates:

```text
model.pkl
```

## Evaluating the Model

For evaluation on the available dataset:

```bash
python evaluate_model.py
```

For rule-based synthetic checks:

```bash
python evaluate_synthetic_rules.py
```

## Evaluation Notes

The project contains two different evaluation approaches:

1. Cross-validation and classification metrics on the available survey dataset
2. Synthetic samples generated from a manually defined aggression-risk rule

The synthetic evaluation is useful for checking whether the model follows the intended rule logic, but it is not an independent real-world test set.

## Application Output

The Streamlit application displays:

- Very low risk
- Low-to-moderate risk
- High risk
- Critical-level presentation

These categories are application-level display bands and are not clinically validated thresholds.

## Limitations

- The model is partly trained with rule-generated synthetic data.
- Some evaluation results may reflect the same rule used to generate synthetic labels.
- The target variable is a simplified binary representation.
- The application should not be used for psychological diagnosis.
- Dataset source and license should be documented.
- Risk thresholds are presentation-oriented rather than clinically validated.

## Future Improvements

- Use a clearly documented real-world dataset
- Separate real and synthetic data during evaluation
- Add a true held-out test set
- Report verified precision, recall, F1, and ROC-AUC results
- Store preprocessing and model steps in a single Scikit-learn Pipeline
- Add model explainability
- Add automated tests
- Deploy the Streamlit application
- Add screenshots
- Document dataset sources and licenses

## Author

**Betül Bostan**

- [GitHub](https://github.com/betul-bostan)
- [LinkedIn](https://www.linkedin.com/in/bet%C3%BCl-bostan-2105942b2/)
