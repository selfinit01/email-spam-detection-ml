
# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# pandas: Data manipulation and analysis
# numpy: Numerical operations
# matplotlib: Data visualization


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv("email_spam_dataset_1000.csv")

# read_csv(): Reads CSV file and converts it into DataFrame

print(f"Shape of Data: {df.shape}")

# shape: Returns (number of rows, number of columns)

print(f"Duplicate values: {df.duplicated().sum()}")

# duplicated(): Checks duplicate rows
# sum(): Counts the total number of duplicate rows

df = df.drop_duplicates()

# drop_duplicates(): Removes duplicate rows from dataset

print(f"Shape after removing duplicates: {df.shape}")

print(f"Describe of Data:\n{df.describe(include='all')}")

# describe(): Provides statistical information about dataset
# include='all': Includes numerical and categorical columns

print(f"Number of null values:\n{df.isnull().sum()}")

# isnull(): Checks missing values
# sum(): Counts missing values in each column

print(f"Subject value counts:\n{df['subject'].value_counts()}")

# value_counts(): Counts how frequently each unique subject appears


# ==========================================
# 3. WORDCLOUD VISUALIZATION
# ==========================================

from wordcloud import WordCloud

def plot_word_plot(data, typ):

    # astype(str): Converts every subject into string
    # join(): Combines all email subjects into one large text corpus

    email_corpus = " ".join(data['subject'].astype(str))

    # WordCloud(): Creates a word cloud visualization

    wc = WordCloud(
        background_color='black',
        max_words=400,
        width=800,
        height=400
    ).generate(email_corpus)

    # generate(): Finds word frequencies and creates word cloud

    plt.figure(figsize=(7, 7))

    # imshow(): Displays the generated word cloud image
    # interpolation='bilinear': Makes the image smoother

    plt.imshow(wc, interpolation='bilinear')

    # title(): Adds a title to visualization

    plt.title(f"WordCloud - {typ}")

    # axis('off'): Hides x-axis and y-axis

    plt.axis("off")

    # show(): Displays the final visualization

    plt.show()


# Visualize non-spam emails

plot_word_plot(df[df["label"] == "ham"], "Non-Spam")

# Visualize spam emails

plot_word_plot(df[df["label"] == "spam"], "Spam")


# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

x = df.drop('label', axis=1)

# x: Contains independent variables (features)
# drop(): Removes the label column
# axis=1: Specifies that we are dropping a column

y = df['label']

# y: Contains dependent variable (target)
# Our target is to predict whether an email is spam or ham


# ==========================================
# 5. LABEL ENCODING
# ==========================================

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

y = le.fit_transform(y)

# LabelEncoder(): Converts categorical labels into numerical values
# fit_transform(): Learns unique labels and transforms them
# Example: ham = 0, spam = 1
# Encoding is performed before train_test_split
# so that training and testing labels are both encoded


# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# train_test_split(): Divides dataset into training and testing data
# test_size=0.2: 80% training and 20% testing
# random_state=42: Keeps the split reproducible
# stratify=y: Maintains the same class distribution in both sets


# ==========================================
# 7. COLUMN TRANSFORMER
# ==========================================

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocessor = ColumnTransformer(
    transformers=[

        # OneHotEncoder(): Converts categorical sender values into numbers
        # handle_unknown='ignore': Handles new sender categories during prediction

        ('sender',
         OneHotEncoder(handle_unknown='ignore'),
         ['sender']),

        # TfidfVectorizer(): Converts raw subject text into numerical features
        # It gives importance to meaningful and relatively rare words

        ('subject',
         TfidfVectorizer(),
         'subject'),

        # Converts email body text into numerical TF-IDF features

        ('body',
         TfidfVectorizer(),
         'email_body'),

        # StandardScaler(): Standardizes numerical link counts
        # Helps keep numerical features on a comparable scale

        ('links',
         StandardScaler(),
         ['links_count'])
    ]
)


# ==========================================
# 8. PIPELINE
# ==========================================

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

model = Pipeline([

    # First step: Preprocess all dataset columns
    ('preprocessor', preprocessor),

    # Second step: Train Logistic Regression classifier
    ('classifier', LogisticRegression(max_iter=1000))

])

# Pipeline(): Connects preprocessing and model training
# fit(): Learns preprocessing parameters and trains the ML model
# max_iter=1000: Allows Logistic Regression up to 1000 iterations

model.fit(x_train, y_train)


# ==========================================
# 9. PREDICTION
# ==========================================

y_pred = model.predict(x_test)

# predict(): Predicts labels for unseen testing data
# y_pred: Contains predicted spam/ham labels


# ==========================================
# 10. MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# accuracy_score(): Calculates correct predictions / total predictions

print("Accuracy:", accuracy_score(y_test, y_pred))


# classification_report():
# Calculates precision, recall, F1-score and support
# target_names: Displays original class names instead of encoded numbers

print(
    classification_report(
        y_test,
        y_pred,
        target_names=le.classes_
    )
)


# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

# confusion_matrix(): Shows correct and incorrect predictions
# True Positive, True Negative, False Positive and False Negative

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=le.classes_
).plot()

# ConfusionMatrixDisplay(): Creates a visual confusion matrix
# plot(): Displays the confusion matrix

plt.show()


# ==========================================
# 12. PREDICT NEW EMAIL
# ==========================================

new_email = pd.DataFrame({

    'sender': ['offers@example-promo.com'],

    'subject': ['Congratulations! You won a prize'],

    'email_body': [
        'Click here to claim your free cash reward now'
    ],

    'links_count': [4]

})

# Creates a new email with the same feature columns
# that were used during model training

prediction = model.predict(new_email)

# predict(): Predicts whether the new email is spam or ham

# inverse_transform(): Converts encoded prediction back
# into its original categorical label

print("Prediction:", le.inverse_transform(prediction)[0])
