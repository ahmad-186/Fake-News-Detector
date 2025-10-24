"""
Fake News Detector - Streamlit App
===================================
A beginner-friendly web application to detect fake news using machine learning.

HOW TO RUN:
1. Open terminal/command prompt
2. Navigate to your project folder: cd path/to/your/project
3. Run: streamlit run app.py
4. The app will open in your browser automatically!
"""

# Step 1: Import necessary libraries
# ------------------------------------
import streamlit as st  # Streamlit creates the web interface
import joblib           # Loads our saved machine learning models
import os               # Handles file paths
import pandas as pd     # Works with data tables
from datetime import datetime  # Shows current date/time

# Import text processing libraries (needed for TextPreprocessor)
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer, WordNetLemmatizer

# Download NLTK data if not already present
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('wordnet', quiet=True)

# Step 2: Define TextPreprocessor Class (MUST match training script!)
# --------------------------------------------------------------------
# This is the SAME class used during training - it MUST be defined here
class TextPreprocessor:
    """
    Cleans and preprocesses text data for fake news detection.
    This class MUST be identical to the one used during training!
    """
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

# Step 3: Configure the Streamlit page
# --------------------------------------
# This sets up how your webpage looks
st.set_page_config(
    page_title="Fake News Detector",  # Browser tab title
    page_icon="📰",                    # Browser tab icon
    layout="wide",                     # Use full width of screen
    initial_sidebar_state="expanded"   # Show sidebar by default
)

# Step 4: Add custom CSS for better styling
# ------------------------------------------
# This makes the app look prettier
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #E3F2FD, #BBDEFB);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .fake-news {
        background-color: #FFEBEE;
        color: #C62828;
        border: 3px solid #EF5350;
    }
    .real-news {
        background-color: #E8F5E9;
        color: #2E7D32;
        border: 3px solid #66BB6A;
    }
    .info-box {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #1E88E5;
    }
    </style>
""", unsafe_allow_html=True)

# Step 5: Load the trained models
# --------------------------------
# This function loads our saved machine learning models
@st.cache_resource  # Cache the models so they load only once (faster!)
def load_models():
    """
    Load all saved models and preprocessor from the artifacts folder.
    
    Returns:
        tuple: (ensemble_model, preprocessor, best_models, label_map)
    """
    try:
        # Check if artifacts folder exists
        if not os.path.exists('artifacts'):
            st.error("❌ Artifacts folder not found! Please run the training pipeline first.")
            return None, None, None, None
        
        # Load the ensemble model (our best model combining top 3 models)
        ensemble_model = joblib.load('artifacts/ensemble_model.joblib')
        
        # Load the text preprocessor (cleans and prepares text)
        preprocessor = joblib.load('artifacts/text_preprocessor.joblib')
        
        # Load individual models (for comparison)
        best_models = joblib.load('artifacts/best_models.joblib')

        # Load model results
        model_results = joblib.load('artifacts/model_results.joblib')

        return ensemble_model, preprocessor, best_models, model_results

    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        st.info("💡 Make sure you've run 'Fixed_Pipeline.py' first to train and save the models!")
        st.exception(e)  # Show detailed error for debugging
        return None, None, None, None

# Step 6: Create prediction function
# -----------------------------------
def predict_news(text, model, preprocessor):
    """
    Predict if a news article is FAKE or REAL.
    
    Parameters:
        text (str): The news article text to analyze
        model: The trained machine learning model
        preprocessor: The text cleaning tool
    
    Returns:
        tuple: (prediction, probabilities)
    """
    # Clean the input text (remove URLs, special characters, etc.)
    cleaned_text = preprocessor.clean_text(text)
    
    # Make prediction (0 = FAKE, 1 = REAL)
    prediction = model.predict([cleaned_text])[0]
    
    # Get confidence scores for both FAKE and REAL
    probabilities = model.predict_proba([cleaned_text])[0]
    
    # Convert prediction to readable format
    label = 'REAL' if prediction == 1 else 'FAKE'
    
    return label, probabilities

# Step 7: Load models when app starts
# ------------------------------------
with st.spinner('🔄 Loading models... Please wait...'):
    ensemble_model, preprocessor, best_models, results = load_models()

# Step 8: Create the main app header
# -----------------------------------
st.markdown('<h1 class="main-header">📰 Fake News Detector</h1>', unsafe_allow_html=True)
st.markdown("**Powered by Machine Learning** | Detect misinformation instantly!")

# Step 9: Check if models loaded successfully
# --------------------------------------------
if ensemble_model is None:
    st.warning("⚠️ Please run the training pipeline first!")
    st.code("python Fixed_Pipeline.py", language="bash")
    st.stop()  # Stop the app here

# Step 10: Create sidebar with information
# ----------------------------------------
with st.sidebar:
    st.header("ℹ️ About This App")
    st.markdown("""
    This app uses **5 machine learning models** to detect fake news:
    
    1. 🔢 **Naive Bayes** - Fast probabilistic model
    2. 📊 **Logistic Regression** - Linear classifier
    3. 🌲 **Random Forest** - Tree-based ensemble
    4. 🎯 **SVM** - Support Vector Machine
    5. 🚀 **XGBoost** - Gradient boosting
    
    The final prediction uses an **ensemble** of the top 3 models!
    """)
    
    st.markdown("---")
    
    # Show model performance
    if results:
        st.subheader("📊 Model Accuracies")
        for model_name, model_result in results.items():
            accuracy = model_result['accuracy'] * 100
            st.metric(model_name, f"{accuracy:.2f}%")
    
    st.markdown("---")
    st.caption(f"🕐 Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# Step 11: Create the main input area
# ------------------------------------
st.subheader("🔍 Enter News Article to Analyze")

# Create tabs for different input methods
tab1, tab2 = st.tabs(["✍️ Write/Paste Text", "📝 Try Examples"])

with tab1:
    # Text input area
    st.markdown('<div class="info-box">💡 <b>Tip:</b> Paste a news article title and content below.</div>', 
                unsafe_allow_html=True)
    
    # Input fields
    col1, col2 = st.columns([1, 2])
    
    with col1:
        title_input = st.text_input("News Title (optional):", 
                                     placeholder="Enter the headline...")
    
    with col2:
        text_input = st.text_area("News Content:", 
                                  height=200,
                                  placeholder="Paste the full article text here...")
    
    # Combine title and text
    full_text = f"{title_input} {text_input}".strip()
    
    # Predict button
    if st.button("🔍 Analyze News", type="primary", use_container_width=True):
        if len(full_text) < 10:
            st.warning("⚠️ Please enter more text (at least 10 characters)")
        else:
            # Show loading spinner while predicting
            with st.spinner('🤔 Analyzing article...'):
                # Make prediction
                prediction, probabilities = predict_news(full_text, ensemble_model, preprocessor)
                
                # Calculate confidence
                fake_confidence = probabilities[0] * 100
                real_confidence = probabilities[1] * 100
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Analysis Results")
                
                # Show prediction with colored box
                if prediction == "FAKE":
                    st.markdown(f'<div class="prediction-box fake-news">🚨 FAKE NEWS DETECTED</div>', 
                               unsafe_allow_html=True)
                    st.error("⚠️ This article shows characteristics of fake news!")
                else:
                    st.markdown(f'<div class="prediction-box real-news">✅ REAL NEWS</div>', 
                               unsafe_allow_html=True)
                    st.success("✓ This article appears to be legitimate!")
                
                # Show confidence scores
                st.subheader("🎯 Confidence Scores")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        label="FAKE Probability",
                        value=f"{fake_confidence:.1f}%",
                        delta=None
                    )
                    st.progress(fake_confidence / 100)
                
                with col2:
                    st.metric(
                        label="REAL Probability", 
                        value=f"{real_confidence:.1f}%",
                        delta=None
                    )
                    st.progress(real_confidence / 100)
                
                # Show interpretation
                st.markdown("---")
                st.subheader("💡 What does this mean?")
                
                if prediction == "FAKE":
                    if fake_confidence > 90:
                        st.warning("🔴 **Very High Confidence** - This article is very likely fake news.")
                    elif fake_confidence > 70:
                        st.warning("🟠 **High Confidence** - This article is likely fake news.")
                    else:
                        st.info("🟡 **Moderate Confidence** - This article may contain misinformation.")
                else:
                    if real_confidence > 90:
                        st.success("🟢 **Very High Confidence** - This article is very likely authentic.")
                    elif real_confidence > 70:
                        st.success("🔵 **High Confidence** - This article is likely authentic.")
                    else:
                        st.info("🟡 **Moderate Confidence** - This article appears mostly credible.")

with tab2:
    # Example news articles
    st.markdown("### 📚 Try These Examples")
    
    example_fake = """
    **Title:** BREAKING: Scientists Discover Miracle Cure That Doctors Don't Want You to Know!
    
    **Content:** An amazing breakthrough has been hidden from the public for years! 
    This one simple trick will cure all diseases and make you live forever. 
    Big Pharma doesn't want you to know about this incredible discovery. 
    Share this before they delete it! Click here to learn the secret that will 
    shock you and change your life forever!
    """
    
    example_real = """
    **Title:** Global Climate Summit Concludes with New Emissions Targets
    
    **Content:** World leaders concluded a three-day climate summit in Geneva today, 
    agreeing to reduce carbon emissions by 45% by 2030. The agreement, signed by 
    representatives from 150 countries, includes specific measures for transitioning 
    to renewable energy sources. Environmental scientists cautiously welcomed the 
    deal while noting that implementation will require significant political will 
    and financial investment from participating nations.
    """
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🚨 Example: Fake News")
        st.text_area("Fake news example:", value=example_fake, height=250, key="fake_example", disabled=True)
        if st.button("Analyze This (Fake)", use_container_width=True):
            prediction, probabilities = predict_news(example_fake, ensemble_model, preprocessor)
            st.metric("Prediction", prediction)
            st.progress(probabilities[0] if prediction == "FAKE" else probabilities[1])
    
    with col2:
        st.markdown("#### ✅ Example: Real News")
        st.text_area("Real news example:", value=example_real, height=250, key="real_example", disabled=True)
        if st.button("Analyze This (Real)", use_container_width=True):
            prediction, probabilities = predict_news(example_real, ensemble_model, preprocessor)
            st.metric("Prediction", prediction)
            st.progress(probabilities[0] if prediction == "FAKE" else probabilities[1])

# Step 12: Add footer
# -------------------
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>⚠️ <b>Disclaimer:</b> This tool is for educational purposes. 
        Always verify news from multiple trusted sources.</p>
        <p>Made with ❤️ using Streamlit and Scikit-learn</p>
    </div>
""", unsafe_allow_html=True)