from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


def preprocess_text(text):
    """Clean and normalize text for better matching"""
    # Convert to lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def extract_keywords(text):
    """Extract meaningful keywords from text"""
    # Remove stopwords
    stop_words = set(stopwords.words('english'))

    # Additional custom stopwords for resumes
    custom_stops = {'experience', 'work', 'skill', 'skills', 'year', 'years',
                    'month', 'months', 'project', 'projects', 'responsibility',
                    'responsibilities', 'duties', 'role', 'position', 'job',
                    'company', 'companies', 'organization', 'team', 'worked',
                    'working', 'used', 'using', 'include', 'includes',
                    'including', 'required', 'requirements', 'qualifications',
                    'qualification', 'prefer', 'preferred', 'plus', 'etc',
                    'strong', 'ability', 'abilities', 'excellent', 'good',
                    'minimum', 'least', 'plus', 'per', 'via', 'well'}

    stop_words.update(custom_stops)

    words = word_tokenize(text)
    keywords = [
        word for word in words if word not in stop_words and len(word) > 2]

    return keywords


def calculate_similarity(resume_text, job_desc):
    """Calculate enhanced similarity score between resume and job description"""

    # Preprocess both texts
    resume_clean = preprocess_text(resume_text)
    job_clean = preprocess_text(job_desc)

    # Extract keywords
    resume_keywords = extract_keywords(resume_clean)
    job_keywords = extract_keywords(job_clean)

    if not job_keywords:
        return 0.0

    # Method 1: TF-IDF Cosine Similarity (original)
    docs = [resume_clean, job_clean]
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    matrix = tfidf.fit_transform(docs)
    tfidf_score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]

    # Method 2: Keyword Overlap Score
    resume_keyword_set = set(resume_keywords)
    job_keyword_set = set(job_keywords)

    if len(job_keyword_set) > 0:
        matching_keywords = resume_keyword_set.intersection(job_keyword_set)
        keyword_overlap_score = len(matching_keywords) / len(job_keyword_set)
    else:
        keyword_overlap_score = 0

    # Method 3: Weighted Keyword Match (important keywords count more)
    # Count keyword frequency in job description
    keyword_importance = {}
    for keyword in job_keywords:
        keyword_importance[keyword] = job_keywords.count(keyword)

    total_importance = sum(keyword_importance.values())
    matched_importance = 0

    for keyword in resume_keywords:
        if keyword in keyword_importance:
            matched_importance += keyword_importance[keyword]

    if total_importance > 0:
        weighted_score = matched_importance / total_importance
    else:
        weighted_score = 0

    # Combine all methods with weights
    # TF-IDF: 30%, Keyword Overlap: 35%, Weighted Match: 35%
    combined_score = (tfidf_score * 0.30) + \
        (keyword_overlap_score * 0.35) + (weighted_score * 0.35)

    # Convert to percentage
    final_score = combined_score * 100

    # Cap at 100%
    if final_score > 100:
        final_score = 100.0

    # Round to 2 decimal places
    return round(final_score, 2)
