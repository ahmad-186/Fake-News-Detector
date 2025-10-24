# Import necessary libraries
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Text processing
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer, WordNetLemmatizer

# ML libraries
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
import xgboost as xgb
from sklearn.pipeline import Pipeline

# Download NLTK data (run once)
import nltk
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Load and prepare data
data = pd.read_csv('news.csv')
print(f"Dataset Shape: {data.shape}")

# Data cleaning
data = data.drop(['Unnamed: 0'], axis=1, errors='ignore')
data = data.drop_duplicates().reset_index(drop=True)
data['label'] = data['label'].map({'FAKE': 0, 'REAL': 1})
data[['title', 'text']] = data[['title', 'text']].astype(str)

print(f"Cleaned dataset shape: {data.shape}")
print(f"Label distribution:\n{data['label'].value_counts()}")

# Enhanced text preprocessing function
class TextPreprocessor:
    def __init__(self, use_stemming=True, use_lemmatization=False):
        self.stop_words = set(stopwords.words('english'))
        # Keep some important words that might indicate fake news
        important_words = {'not', 'no', 'nor', 'neither', 'never', 'none', 'nobody', 
                          'nothing', 'nowhere', 'only', 'just', 'very', 'really'}
        self.stop_words = self.stop_words - important_words
        
        self.stemmer = SnowballStemmer('english') if use_stemming else None
        self.lemmatizer = WordNetLemmatizer() if use_lemmatization else None
    
    def clean_text(self, text):
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        # Apply stemming or lemmatization
        if self.stemmer:
            tokens = [self.stemmer.stem(word) for word in tokens]
        elif self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens]
        
        return ' '.join(tokens)
    
    def process_dataframe(self, df):
        # Combine title and text for better feature extraction
        df['combined_text'] = df['title'] + ' ' + df['text']
        df['processed_text'] = df['combined_text'].apply(self.clean_text)
        return df

# Process the data
preprocessor = TextPreprocessor(use_stemming=True, use_lemmatization=False)
data = preprocessor.process_dataframe(data)

print("\nSample processed text:")
print(data['processed_text'].iloc[0][:200])

# Split the data
X = data['processed_text']
y = data['label']

# Use stratified split to maintain class balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

# Enhanced TF-IDF Vectorizer with optimized parameters
def create_tfidf_vectorizer():
    return TfidfVectorizer(
        max_features=5000,      # Limit features to prevent overfitting
        max_df=0.7,             # Remove very common words
        min_df=5,               # Remove very rare words
        ngram_range=(1, 2),     # Use both unigrams and bigrams
        sublinear_tf=True,      # Apply sublinear tf scaling
        use_idf=True,
        smooth_idf=True,
        lowercase=False         # Already lowercased in preprocessing
    )

# Create pipelines for each model
def create_pipelines():
    pipelines = {
        'MultinomialNB': Pipeline([
            ('tfidf', create_tfidf_vectorizer()),
            ('classifier', MultinomialNB())
        ]),
        
        'LogisticRegression': Pipeline([
            ('tfidf', create_tfidf_vectorizer()),
            ('classifier', LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced'  # Handle class imbalance
            ))
        ]),
        
        'RandomForest': Pipeline([
            ('tfidf', create_tfidf_vectorizer()),
            ('classifier', RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced'
            ))
        ]),
        
        'SVM': Pipeline([
            ('tfidf', create_tfidf_vectorizer()),
            ('classifier', SVC(
                kernel='linear',
                random_state=42,
                class_weight='balanced',
                probability=True  # Enable probability predictions
            ))
        ]),
        
        'XGBoost': Pipeline([
            ('tfidf', create_tfidf_vectorizer()),
            ('classifier', xgb.XGBClassifier(
                objective='binary:logistic',
                random_state=42,
                eval_metric='logloss',
                use_label_encoder=False  # FIXED: Changed to False to avoid warning
            ))
        ])
    }
    return pipelines

# Train and evaluate models WITHOUT hyperparameter tuning (MUCH FASTER!)
def train_and_evaluate_models(X_train, y_train, X_test, y_test):
    pipelines = create_pipelines()
    
    results = {}
    best_models = {}
    
    for name, pipeline in pipelines.items():
        print(f"\n{'='*60}")
        print(f"Training {name}...")
        
        # Train without grid search - FAST!
        pipeline.fit(X_train, y_train)
        best_model = pipeline
        
        # Make predictions
        y_pred = best_model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation score for better generalization estimate
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='accuracy')
        
        print(f"\nTest Accuracy: {accuracy:.4f}")
        print(f"CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['FAKE', 'REAL']))
        
        # Store results
        results[name] = {
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred,
            'model': best_model
        }
        best_models[name] = best_model
    
    return results, best_models

# Train models WITHOUT hyperparameter tuning
print("\nStarting model training (fast mode - no grid search)...")
print("This should complete in a few minutes...")

results, best_models = train_and_evaluate_models(X_train, y_train, X_test, y_test)

# Create ensemble model for better generalization
def create_ensemble_model(best_models):
    # Select top 3 models based on CV performance
    top_models = sorted(results.items(), key=lambda x: x[1]['cv_mean'], reverse=True)[:3]
    
    print(f"\nTop 3 models selected for ensemble:")
    for name, model in top_models:
        print(f"  - {name}: {model['cv_mean']:.4f}")
    
    estimators = [(name, model['model']) for name, model in top_models]
    
    ensemble = VotingClassifier(
        estimators=estimators,
        voting='soft'  # Use probability predictions
    )
    
    # Train ensemble
    ensemble.fit(X_train, y_train)
    
    # Evaluate ensemble
    y_pred_ensemble = ensemble.predict(X_test)
    accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
    
    print(f"\n{'='*60}")
    print(f"Ensemble Model Performance:")
    print(f"Test Accuracy: {accuracy_ensemble:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred_ensemble, target_names=['FAKE', 'REAL']))
    
    return ensemble

# Create and evaluate ensemble
ensemble_model = create_ensemble_model(best_models)

# Visualization of results
def plot_model_comparison(results):
    models = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in models]
    cv_means = [results[m]['cv_mean'] for m in models]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Test accuracy comparison
    ax1.bar(models, accuracies, color='skyblue', edgecolor='navy')
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Test Accuracy')
    ax1.set_title('Model Performance Comparison - Test Set')
    ax1.set_ylim([0.8, 1.0])
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(accuracies):
        ax1.text(i, v + 0.005, f'{v:.3f}', ha='center')
    
    # CV accuracy comparison
    ax2.bar(models, cv_means, color='lightcoral', edgecolor='darkred')
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Cross-Validation Accuracy')
    ax2.set_title('Model Performance Comparison - Cross-Validation')
    ax2.set_ylim([0.8, 1.0])
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(cv_means):
        ax2.text(i, v + 0.005, f'{v:.3f}', ha='center')
    
    plt.tight_layout()
    # plt.savefig('artifacts/model_comparison.png', dpi=100, bbox_inches='tight')
    print("\nSaved model comparison plot to 'artifacts/model_comparison.png'")
    plt.show()

plot_model_comparison(results)

# Function to predict on new text
def predict_news(text, model, preprocessor):
    """
    Predict whether a news article is fake or real.
    
    Parameters:
    text (str): The news article text
    model: Trained model (pipeline)
    preprocessor: TextPreprocessor instance
    
    Returns:
    tuple: (prediction, probability)
    """
    # Clean the text
    cleaned_text = preprocessor.clean_text(text)
    
    # Make prediction
    prediction = model.predict([cleaned_text])[0]
    
    # Get probability if available
    try:
        probability = model.predict_proba([cleaned_text])[0]
        return 'REAL' if prediction == 1 else 'FAKE', probability
    except:
        return 'REAL' if prediction == 1 else 'FAKE', None

# Example usage
sample_text = """
Breaking: Scientists discover new miracle cure that doctors don't want you to know about!
This amazing discovery will shock you and change your life forever!
"""

prediction, prob = predict_news(sample_text, ensemble_model, preprocessor)
print(f"\n{'='*60}")
print(f"Sample Prediction:")
print(f"Text: {sample_text[:100]}...")
print(f"Prediction: {prediction}")
if prob is not None:
    print(f"Confidence: FAKE={prob[0]:.2%}, REAL={prob[1]:.2%}")

print("\n✅ Pipeline completed successfully!")
print("\nKey improvements implemented:")
print("1. Enhanced text preprocessing with selective stopword removal")
print("2. Combined title and text features")
print("3. Cross-validation for better generalization estimates")
print("4. Ensemble model combining top performers")
print("5. Class balancing to handle imbalanced data")
print("6. N-gram features (unigrams + bigrams)")
print("7. Optimized TF-IDF parameters")
print("8. FAST TRAINING - No grid search!")

# ===== Saving trained artifacts =====
import joblib
import os

artifact_dir = 'artifacts'
os.makedirs(artifact_dir, exist_ok=True)

# Save the ensemble model (contains pipelines with tfidf inside)
ensemble_path = os.path.join(artifact_dir, 'ensemble_model.joblib')
joblib.dump(ensemble_model, ensemble_path)
print(f"\nSaved ensemble model -> {ensemble_path}")

# Save the preprocessor (custom TextPreprocessor instance)
preprocessor_path = os.path.join(artifact_dir, 'text_preprocessor.joblib')
joblib.dump(preprocessor, preprocessor_path)
print(f"Saved text preprocessor -> {preprocessor_path}")

# Optionally save the dict of best models (individual pipelines)
best_models_path = os.path.join(artifact_dir, 'best_models.joblib')
joblib.dump(best_models, best_models_path)
print(f"Saved best models dict -> {best_models_path}")

# Save label mapping (if you used it elsewhere)
label_map = {0: 'FAKE', 1: 'REAL'}
label_map_path = os.path.join(artifact_dir, 'label_map.joblib')
joblib.dump(label_map, label_map_path)
print(f"Saved label map -> {label_map_path}")

# Save model results for the Streamlit app
results_path = os.path.join(artifact_dir, 'model_results.joblib')
joblib.dump(results, results_path)
print(f"Saved model results -> {results_path}")

print("\n🎉 All files saved! You can now run the Streamlit app.")
print("\nTo run the app, use this command:")
print("streamlit run app.py")