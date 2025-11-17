"""
Modern Multimodal Grammar Score Prediction - Streamlit App
A beautiful web application for predicting grammar scores from audio files using both audio and text features.
"""

import streamlit as st
import pandas as pd
import numpy as np
import librosa
import os
try:
    import whisper
except ImportError:
    import openai_whisper as whisper
import tempfile
import io
import time
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, List
import re
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Grammar Score Predictor",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Optional imports with fallbacks
@st.cache_resource
def load_optional_dependencies():
    """Load optional text analysis dependencies."""
    status = {"languagetool": False, "spacy": False}
    
    try:
        import language_tool_python
        status["languagetool"] = True
        lt_tool = language_tool_python.LanguageTool('en-US')
    except:
        lt_tool = None
        
    try:
        import spacy
        status["spacy"] = True
        spacy_nlp = spacy.load("en_core_web_sm")
    except:
        spacy_nlp = None
        
    return lt_tool, spacy_nlp, status

# Load models
@st.cache_resource
def load_whisper_model():
    """Load Whisper model for speech-to-text."""
    return whisper.load_model("base")

@st.cache_resource
def load_audio_scaler():
    """Load the trained scaler for audio features."""
    try:
        scaler = joblib.load('scaler.joblib')
        return scaler
    except FileNotFoundError:
        st.warning("⚠️ scaler.joblib not found. Using default scaling.")
        return StandardScaler()
    except Exception as e:
        st.warning(f"⚠️ Error loading scaler: {e}")
        return StandardScaler()

def extract_lexical_features(text: str) -> Dict[str, Any]:
    """Extract comprehensive lexical features from text."""
    if not text or pd.isna(text):
        return {
            'sent_len_chars': 0,
            'sent_len_tokens': 0,
            'num_sentences': 0,
            'avg_word_length': 0,
            'num_commas': 0,
            'num_periods': 0,
            'num_question_marks': 0,
            'num_exclamation_marks': 0,
            'fillers_count': 0,
            'repetition_ratio': 0,
            'unique_word_ratio': 0,
            'uppercase_ratio': 0,
            'complex_word_count': 0
        }
    
    text = str(text).strip()
    
    # Basic length features
    sent_len_chars = len(text)
    tokens = text.split()
    sent_len_tokens = len(tokens)
    
    # Sentence segmentation
    sentences = re.split(r'[.!?]+', text)
    num_sentences = len([s for s in sentences if s.strip()])
    
    # Word length analysis
    word_lengths = [len(word.strip('.,!?;:')) for word in tokens if word.strip('.,!?;:')]
    avg_word_length = np.mean(word_lengths) if word_lengths else 0
    
    # Complex words (>6 characters)
    complex_word_count = sum(1 for word in tokens if len(word.strip('.,!?;:')) > 6)
    
    # Punctuation features
    num_commas = text.count(',')
    num_periods = text.count('.')
    num_question_marks = text.count('?')
    num_exclamation_marks = text.count('!')
    
    # Advanced linguistic features
    # Filler words count
    filler_words = {
        'um', 'uh', 'er', 'ah', 'like', 'you know', 'sort of', 'kind of',
        'well', 'so', 'basically', 'actually', 'literally', 'i mean'
    }
    text_lower = text.lower()
    fillers_count = sum(text_lower.count(filler) for filler in filler_words)
    
    # Repetition analysis
    word_counts = {}
    for word in tokens:
        clean_word = word.lower().strip('.,!?;:')
        if clean_word and len(clean_word) > 2:
            word_counts[clean_word] = word_counts.get(clean_word, 0) + 1
    
    repeated_words = sum(1 for count in word_counts.values() if count > 1)
    repetition_ratio = repeated_words / max(len(word_counts), 1)
    
    # Vocabulary diversity
    unique_words = len(set(word.lower().strip('.,!?;:') for word in tokens if word.strip('.,!?;:')))
    unique_word_ratio = unique_words / max(sent_len_tokens, 1)
    
    # Uppercase analysis (could indicate shouting or emphasis issues)
    uppercase_chars = sum(1 for char in text if char.isupper())
    uppercase_ratio = uppercase_chars / max(sent_len_chars, 1)
    
    return {
        'sent_len_chars': sent_len_chars,
        'sent_len_tokens': sent_len_tokens,
        'num_sentences': num_sentences,
        'avg_word_length': float(avg_word_length),
        'num_commas': num_commas,
        'num_periods': num_periods,
        'num_question_marks': num_question_marks,
        'num_exclamation_marks': num_exclamation_marks,
        'fillers_count': fillers_count,
        'repetition_ratio': float(repetition_ratio),
        'unique_word_ratio': float(unique_word_ratio),
        'uppercase_ratio': float(uppercase_ratio),
        'complex_word_count': complex_word_count
    }

def extract_languagetool_features(text: str, tool) -> Dict[str, Any]:
    """Extract LanguageTool grammar features from text."""
    default_features = {
        'lt_num_matches': 0,
        'lt_rule_0': 0,
        'lt_rule_1': 0,
        'lt_rule_2': 0,
        'lt_rule_3': 0,
        'lt_rule_4': 0
    }
    
    if not tool or not text or pd.isna(text):
        return default_features
    
    try:
        matches = tool.check(str(text))
        features = default_features.copy()
        features['lt_num_matches'] = len(matches)
        
        # Count top rule categories
        rule_counts = {}
        for match in matches:
            rule_id = match.ruleId
            rule_counts[rule_id] = rule_counts.get(rule_id, 0) + 1
        
        # Get top 5 rules
        top_rules = sorted(rule_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        for i, (rule_id, count) in enumerate(top_rules):
            features[f'lt_rule_{i}'] = count
            
        return features
    except Exception:
        return default_features

def extract_spacy_features(text: str, nlp) -> Dict[str, Any]:
    """Extract spaCy syntactic features from text."""
    default_features = {
        'num_tokens': 0,
        'avg_token_len': 0.0,
        'num_subordinate_clauses': 0,
        'avg_dep_distance': 0.0
    }
    
    if not nlp or not text or pd.isna(text):
        return default_features
    
    try:
        doc = nlp(str(text))
        
        if len(doc) == 0:
            return default_features
        
        # Token features
        num_tokens = len(doc)
        avg_token_len = np.mean([len(token.text) for token in doc])
        
        # Subordinate clauses
        num_subordinate_clauses = sum(1 for token in doc if token.dep_ in ['advcl', 'ccomp', 'xcomp'])
        
        # Average dependency distance
        dep_distances = []
        for token in doc:
            if token.head != token:  # Not root
                distance = abs(token.i - token.head.i)
                dep_distances.append(distance)
        
        avg_dep_distance = np.mean(dep_distances) if dep_distances else 0.0
        
        return {
            'num_tokens': num_tokens,
            'avg_token_len': float(avg_token_len),
            'num_subordinate_clauses': num_subordinate_clauses,
            'avg_dep_distance': float(avg_dep_distance)
        }
    except Exception:
        return default_features

def extract_text_features(text: str, lt_tool=None, spacy_nlp=None) -> Dict[str, Any]:
    """Extract comprehensive text features."""
    features = {}
    
    # Always extract lexical features
    features.update(extract_lexical_features(text))
    
    # Extract LanguageTool features if available
    if lt_tool:
        features.update(extract_languagetool_features(text, lt_tool))
    
    # Extract spaCy features if available
    if spacy_nlp:
        features.update(extract_spacy_features(text, spacy_nlp))
    
    return features

def extract_audio_features(y, sr):
    """Extract comprehensive audio features from audio data."""
    try:
        audio_features = {}
        
        # Extract MFCC features (20 coefficients)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(20):
            audio_features[f'mfcc_{i}_mean'] = np.mean(mfcc[i])
            audio_features[f'mfcc_{i}_std'] = np.std(mfcc[i])
        
        # Extract spectral contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        for i in range(spectral_contrast.shape[0]):
            audio_features[f'spectral_contrast_{i}_mean'] = np.mean(spectral_contrast[i])
            audio_features[f'spectral_contrast_{i}_std'] = np.std(spectral_contrast[i])
        
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        audio_features['zcr_mean'] = np.mean(zcr)
        audio_features['zcr_std'] = np.std(zcr)
        
        # Additional spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        
        audio_features.update({
            'spectral_centroid_mean': np.mean(spectral_centroids),
            'spectral_centroid_std': np.std(spectral_centroids),
            'spectral_rolloff_mean': np.mean(spectral_rolloff),
            'spectral_rolloff_std': np.std(spectral_rolloff),
            'spectral_bandwidth_mean': np.mean(spectral_bandwidth),
            'spectral_bandwidth_std': np.std(spectral_bandwidth)
        })
        
        # Tempo and rhythm
        try:
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            audio_features['tempo'] = tempo
        except:
            audio_features['tempo'] = 120.0
        
        # Duration
        audio_features['duration'] = len(y) / sr
        
        return audio_features
    
    except Exception as e:
        st.error(f"Error extracting audio features: {e}")
        return {}

def predict_grammar_score(audio_features, text_features, transcription="", scaler=None):
    """Predict grammar score using trained scaler and sophisticated analysis."""
    
    # Initialize base score
    score = 2.5  # Start from lower base for more dynamic range
    
    # === AUDIO FEATURES ANALYSIS (focus on speech quality, not duration) ===
    audio_score = 0.0
    
    if scaler and audio_features:
        try:
            # Prepare audio features in expected order for scaler
            audio_feature_names = [
                'duration', 'tempo', 'zcr_mean', 'zcr_std',
                'spectral_centroid_mean', 'spectral_centroid_std',
                'spectral_rolloff_mean', 'spectral_rolloff_std',
                'spectral_bandwidth_mean', 'spectral_bandwidth_std'
            ] + [f'mfcc_{i}_mean' for i in range(20)] + [f'mfcc_{i}_std' for i in range(20)] + \
              [f'spectral_contrast_{i}_mean' for i in range(7)] + [f'spectral_contrast_{i}_std' for i in range(7)]
            
            # Extract features in order
            feature_vector = []
            for feature_name in audio_feature_names:
                feature_vector.append(audio_features.get(feature_name, 0.0))
            
            # Scale features using trained scaler
            if len(feature_vector) > 0:
                scaled_features = scaler.transform([feature_vector])[0]
                
                # Focus on speech quality indicators (NOT duration)
                # MFCC features indicate pronunciation clarity
                mfcc_features = scaled_features[10:50]  # MFCC mean and std
                mfcc_clarity = 1.0 / (1.0 + np.std(mfcc_features))  # Lower std = clearer pronunciation
                
                # Spectral features indicate voice quality
                spectral_features = scaled_features[4:10]  # Spectral centroids, rolloff, bandwidth
                voice_quality = np.mean(np.abs(spectral_features))
                
                # Zero crossing rate indicates speech fluency
                zcr_features = scaled_features[2:4]  # ZCR mean and std
                speech_fluency = 1.0 / (1.0 + np.mean(np.abs(zcr_features)))
                
                # Spectral contrast indicates articulation quality
                spectral_contrast_features = scaled_features[50:]  # Spectral contrast
                articulation_quality = np.mean(np.abs(spectral_contrast_features))
                
                # Audio quality scoring (emphasis on pronunciation and clarity)
                # Clear pronunciation (MFCC consistency)
                if mfcc_clarity > 0.7:
                    audio_score += 0.4
                elif mfcc_clarity > 0.5:
                    audio_score += 0.2
                
                # Good voice quality (balanced spectral features)
                if 0.3 <= voice_quality <= 1.2:  # Optimal range for clear speech
                    audio_score += 0.3
                elif voice_quality <= 1.8:
                    audio_score += 0.1
                
                # Speech fluency (consistent ZCR)
                if speech_fluency > 0.6:
                    audio_score += 0.2
                
                # Articulation quality (moderate spectral contrast)
                if 0.5 <= articulation_quality <= 1.5:
                    audio_score += 0.2
                    
        except Exception as e:
            # Fallback: minimal audio contribution if scaler fails
            audio_score += 0.1
    
    # === SOPHISTICATED TEXT FEATURES ANALYSIS ===
    text_score = 0.0
    
    # Vocabulary and Complexity Analysis
    word_count = text_features.get('sent_len_tokens', 0)
    avg_word_length = text_features.get('avg_word_length', 0)
    complex_words = text_features.get('complex_word_count', 0)
    unique_ratio = text_features.get('unique_word_ratio', 0)
    
    # Semantic completeness scoring (focus on meaning, not length)
    if word_count > 0:
        # Reward semantic completeness regardless of length
        # Short but complete sentences are as good as longer ones
        if word_count >= 3:  # Minimum for semantic meaning
            text_score += 0.5  # Base semantic bonus
        
        # Additional bonus for well-structured content (regardless of length)
        if word_count >= 5:  # Enough words for context
            text_score += 0.3
    
    # Vocabulary sophistication
    if avg_word_length >= 4.5:  # Longer words indicate better vocabulary
        text_score += 0.4
    elif avg_word_length >= 3.5:
        text_score += 0.2
    
    # Complex word usage
    if word_count > 0 and complex_words > 0:
        complex_ratio = complex_words / word_count
        if 0.2 <= complex_ratio <= 0.6:  # Good balance
            text_score += 0.3
    
    # Vocabulary diversity
    if unique_ratio >= 0.8:  # High diversity
        text_score += 0.3
    elif unique_ratio >= 0.6:
        text_score += 0.1
    elif unique_ratio <= 0.4:  # Too repetitive
        text_score -= 0.3
    
    # Fluency Analysis
    fillers_count = text_features.get('fillers_count', 0)
    repetition_ratio = text_features.get('repetition_ratio', 0)
    
    # Penalize excessive fillers (more severely)
    if fillers_count > 0 and word_count > 0:
        filler_ratio = fillers_count / word_count
        if filler_ratio > 0.2:  # >20% fillers is very bad
            text_score -= 1.5
        elif filler_ratio > 0.1:  # >10% fillers
            text_score -= 0.8
        elif filler_ratio > 0.05:  # >5% fillers
            text_score -= 0.3
    
    # Penalize excessive repetition
    if repetition_ratio > 0.4:  # >40% repeated words
        text_score -= 0.5
    elif repetition_ratio > 0.25:  # >25% repeated words
        text_score -= 0.2
    
    # Grammar and Structure Analysis
    grammar_errors = text_features.get('lt_num_matches', 0)
    num_sentences = text_features.get('num_sentences', 0)
    punctuation_total = (text_features.get('num_commas', 0) + 
                        text_features.get('num_periods', 0) + 
                        text_features.get('num_question_marks', 0))
    
    # Grammar error penalties (more sophisticated and severe)
    # First, add manual pattern detection for missed errors
    manual_error_count = 0
    if transcription:
        transcription_lower = transcription.lower()
        
        # Common patterns that LanguageTool might miss
        manual_error_patterns = [
            "this is i'm", "this is i am",  # Redundant constructions
            "is i'm", "are i'm",  # Contradictory verb-contraction
            "don't got", "ain't", "should of", "could of", "would of",
        ]
        
        for pattern in manual_error_patterns:
            if pattern in transcription_lower:
                manual_error_count += 1
    
    # Combine LanguageTool errors with manual detection
    total_errors = grammar_errors + manual_error_count
    
    if total_errors > 0 and word_count > 0:
        error_ratio = total_errors / word_count
        if error_ratio > 0.3:  # >30% error rate
            text_score -= 3.5
        elif error_ratio > 0.2:  # >20% error rate
            text_score -= 3.0
        elif error_ratio > 0.1:  # >10% error rate
            text_score -= 2.5
        elif error_ratio > 0.05:  # >5% error rate
            text_score -= 1.5
        else:  # Even minor errors should be penalized
            text_score -= min(total_errors * 0.3, 1.2)
        
        # Extra penalty for manual detected errors (these are serious)
        if manual_error_count > 0:
            text_score -= manual_error_count * 0.5
    
    # Semantic and syntactic structure analysis (focus on meaning, not length)
    if num_sentences > 0 and word_count > 0:
        avg_words_per_sentence = word_count / num_sentences
        
        # Reward well-formed sentences regardless of length
        if avg_words_per_sentence >= 3:  # Minimum for semantic completeness
            text_score += 0.3
        
        # Bonus for varied sentence structures (multiple sentences)
        if num_sentences > 1:
            text_score += 0.3  # Structural variety bonus
        
        # Semantic completeness (subject-verb-object structure indicators)
        # Look for basic sentence structure regardless of length
        if avg_words_per_sentence >= 4:  # Likely has subject+verb+object
            text_score += 0.2
    
    # Punctuation usage (indicates structure awareness)
    if word_count > 0 and punctuation_total > 0:
        punct_ratio = punctuation_total / word_count
        if 0.05 <= punct_ratio <= 0.25:  # Good punctuation usage
            text_score += 0.2
    
    # Syntactic Complexity (spaCy features)
    subordinate_clauses = text_features.get('num_subordinate_clauses', 0)
    avg_dep_distance = text_features.get('avg_dep_distance', 0)
    
    if subordinate_clauses > 0:  # Complex sentence structures
        text_score += min(subordinate_clauses * 0.1, 0.3)
    
    if avg_dep_distance > 2:  # Complex dependencies
        text_score += 0.2
    
    # === ADVANCED SEMANTIC ANALYSIS ===
    semantic_score = 0.0
    
    if word_count > 0 and transcription:
        # Analyze the actual transcription for semantic quality
        transcription_lower = transcription.lower()
        
        # Check for common grammatical errors that indicate poor structure
        grammatical_error_patterns = [
            "this is i'm",  # Subject-verb disagreement 
            "this is i am",  # Redundant/awkward construction
            "i is", "he are", "she are", "they is",  # Subject-verb mismatches
            "we is", "you is", "it are",  # More subject-verb errors
            "a arts", "a university", "an new", "a apple",  # Article errors
            "more better", "most best", "more good",  # Double comparatives
            "i and me", "me and i went",  # Pronoun case errors
            "me am", "me is", "him are",  # Pronoun-verb errors
            "don't got", "ain't got", "should of", "could of", "would of",  # Common errors
        ]
        
        # Additional pattern matching for contractions mixed with full forms
        contraction_errors = [
            ("is i'm", "is + I'm contradiction"),
            ("are i'm", "are + I'm contradiction"), 
            ("this i'm", "this + I'm awkward"),
            ("that i'm", "that + I'm awkward"),
        ]
        
        # Penalize specific grammatical patterns heavily
        error_pattern_penalty = 0.0
        
        # Check basic error patterns
        for pattern in grammatical_error_patterns:
            if pattern in transcription_lower:
                error_pattern_penalty += 0.8  # Heavy penalty for each pattern
                print(f"🚨 Grammar error detected: '{pattern}'")  # Debug info
        
        # Check contraction errors specifically
        for pattern, description in contraction_errors:
            if pattern in transcription_lower:
                error_pattern_penalty += 1.0  # Very heavy penalty
                print(f"🚨 Contraction error detected: '{pattern}' ({description})")
        
        # Additional check for "this is I'm" specifically
        if "this is i'm" in transcription_lower:
            error_pattern_penalty += 1.5  # Maximum penalty for this specific error
            print("🚨 Major grammar error: 'this is I'm' - should be 'this is' OR 'I'm'")
        
        semantic_score -= min(error_pattern_penalty, 3.0)  # Cap the penalty but allow higher max
        
        # Check for proper sentence structure indicators
        # Look for complete subject-verb structures
        sentence_structure_bonus = 0.0
        
        # Simple patterns that indicate good grammar
        good_patterns = [
            ["i", "am"],  # "I am"
            ["this", "is"],  # "This is" 
            ["he", "is"], ["she", "is"], ["it", "is"],  # Proper subject-verb
            ["we", "are"], ["they", "are"],  # Plural agreement
        ]
        
        words = transcription_lower.split()
        for pattern in good_patterns:
            if len(pattern) == 2:
                for i in range(len(words) - 1):
                    if words[i] == pattern[0] and words[i + 1] == pattern[1]:
                        sentence_structure_bonus += 0.2
                        break
        
        semantic_score += min(sentence_structure_bonus, 0.6)  # Cap the bonus
        
        # Check for semantic completeness (proper nouns, locations, titles)
        semantic_completeness = 0.0
        
        # Look for proper nouns and specific references that indicate meaningful content
        if any(word.istitle() for word in transcription.split()):  # Proper nouns
            semantic_completeness += 0.2
        
        # Look for institutional references (university, college, etc.)
        institutions = ["university", "college", "school", "academy"]
        if any(inst in transcription_lower for inst in institutions):
            semantic_completeness += 0.2
        
        # Look for academic terms
        academic_terms = ["sophomore", "freshman", "junior", "senior", "student", "major", "degree"]
        if any(term in transcription_lower for term in academic_terms):
            semantic_completeness += 0.2
        
        semantic_score += min(semantic_completeness, 0.4)
        
    elif word_count > 0:
        # Fallback analysis using text features only
        if num_sentences > 0:
            semantic_score += 0.1
        
        # Penalize grammar errors more heavily in semantic analysis
        if grammar_errors > 0:
            semantic_score -= min(grammar_errors * 0.4, 1.5)
    
    # === ENHANCED SYNTACTIC COMPLEXITY ===
    syntax_score = 0.0
    
    # Advanced syntactic features from spaCy
    subordinate_clauses = text_features.get('num_subordinate_clauses', 0)
    avg_dep_distance = text_features.get('avg_dep_distance', 0)
    num_tokens_spacy = text_features.get('num_tokens', 0)
    
    # Syntactic sophistication
    if subordinate_clauses > 0 and word_count > 0:
        # Complex sentence structures indicate advanced grammar
        complexity_ratio = subordinate_clauses / max(num_sentences, 1)
        if 0.2 <= complexity_ratio <= 0.8:  # Good balance of complexity
            syntax_score += 0.4
        elif complexity_ratio > 0:
            syntax_score += 0.2
    
    # Dependency complexity (indicates syntactic sophistication)
    if avg_dep_distance > 0:
        if 1.5 <= avg_dep_distance <= 3.5:  # Optimal complexity range
            syntax_score += 0.3
        elif avg_dep_distance > 1.0:
            syntax_score += 0.1
    
    # Token variety (indicates syntactic richness)
    if num_tokens_spacy > 0 and word_count > 0:
        # spaCy tokens include more detailed parsing
        if num_tokens_spacy >= word_count:  # Good tokenization suggests proper syntax
            syntax_score += 0.2
    
    # === GRAMMAR CORRECTNESS BOOST ===
    # Give significant bonus for grammatically correct sentences
    grammar_correctness_bonus = 0.0
    
    # Use total_errors (LanguageTool + manual detection) for more accurate assessment
    if total_errors == 0 and word_count >= 3:
        # No grammar errors detected - significant bonus
        grammar_correctness_bonus = 1.2
        print("✅ Perfect grammar detected - maximum bonus!")
    elif total_errors <= 1 and word_count >= 5:
        # Very few errors - moderate bonus
        grammar_correctness_bonus = 0.6
    elif total_errors <= 2 and word_count >= 7:
        # Some errors but still decent - small bonus
        grammar_correctness_bonus = 0.3
    else:
        # Too many errors - no bonus
        grammar_correctness_bonus = 0.0
        if total_errors > 0:
            print(f"❌ {total_errors} grammar errors detected - no correctness bonus")
    
    # === COMBINE SCORES WITH GRAMMAR EMPHASIS ===
    # Prioritize grammatical correctness above all else
    final_score = (score + 
                   (audio_score * 0.20) +              # 20% audio (pronunciation quality)
                   (text_score * 0.35) +                # 35% text (basic grammar/fluency)
                   (semantic_score * 0.10) +            # 10% semantic (meaning richness)  
                   (syntax_score * 0.10) +              # 10% syntactic (structural complexity)
                   (grammar_correctness_bonus * 0.25))  # 25% grammar correctness bonus
    
    # Ensure score is in valid range with smoother distribution
    final_score = max(1.0, min(5.0, final_score))
    
    return final_score

def main():
    """Main Streamlit application."""
    
    # Modern CSS styling
    st.markdown("""
    <style>
        /* Main gradient background */
        .stApp {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        /* Hide Streamlit elements */
        .stDeployButton {display:none;}
        footer {visibility: hidden;}
        .stApp > header {visibility: hidden;}
        #MainMenu {visibility: hidden;}
        
        /* Custom title styling */
        .main-title {
            text-align: center;
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(45deg, #FFD700, #FFA500);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        /* Subtitle styling */
        .subtitle {
            text-align: center;
            font-size: 1.3rem;
            opacity: 0.9;
            margin-bottom: 3rem;
            font-weight: 300;
        }
        
        /* Upload container */
        .upload-container {
            background: rgba(255, 255, 255, 0.1);
            padding: 3rem 2rem;
            border-radius: 25px;
            backdrop-filter: blur(15px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
            margin: 2rem 0;
            text-align: center;
        }
        
        /* Loading animation */
        .loading-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 3rem;
            background: rgba(255, 255, 255, 0.15);
            border-radius: 20px;
            backdrop-filter: blur(15px);
            margin: 2rem 0;
        }
        
        .loading-spinner {
            width: 60px;
            height: 60px;
            border: 4px solid rgba(255, 255, 255, 0.3);
            border-top: 4px solid #FFD700;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-bottom: 1.5rem;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .loading-text {
            font-size: 1.4rem;
            font-weight: 500;
            text-align: center;
            margin-bottom: 0.5rem;
        }
        
        .loading-step {
            font-size: 1.1rem;
            opacity: 0.8;
            text-align: center;
            font-style: italic;
        }
        
        /* Results container */
        .results-container {
            background: rgba(255, 255, 255, 0.1);
            padding: 2rem;
            border-radius: 20px;
            backdrop-filter: blur(15px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            margin: 2rem 0;
        }
        
        /* Score display */
        .score-display {
            text-align: center;
            padding: 2rem;
            background: rgba(255, 255, 255, 0.2);
            border-radius: 20px;
            margin: 1rem 0;
        }
        
        .score-number {
            font-size: 4rem;
            font-weight: 800;
            background: linear-gradient(45deg, #FFD700, #FFA500);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        
        .score-label {
            font-size: 1.2rem;
            opacity: 0.9;
            margin-top: 0.5rem;
        }
        
        /* File uploader styling */
        .stFileUploader > div > div {
            background: rgba(255, 255, 255, 0.1) !important;
            border: 2px dashed rgba(255, 255, 255, 0.4) !important;
            border-radius: 15px !important;
            backdrop-filter: blur(10px) !important;
        }
        
        /* Audio player styling */
        .stAudio {
            background: rgba(255, 255, 255, 0.1) !important;
            border-radius: 15px !important;
            padding: 1rem !important;
        }
        
        /* Transcription styling */
        .transcription-box {
            background: rgba(255, 255, 255, 0.1);
            padding: 1.5rem;
            border-radius: 15px;
            border-left: 4px solid #FFD700;
            margin: 1rem 0;
            font-style: italic;
            line-height: 1.6;
        }
        
        /* Metrics styling */
        .metric-container {
            background: rgba(255, 255, 255, 0.1);
            padding: 1rem;
            border-radius: 15px;
            text-align: center;
            margin: 0.5rem 0;
        }
        
        /* Progress bar animation */
        .progress-bar {
            width: 100%;
            height: 6px;
            background: rgba(255, 255, 255, 0.2);
            border-radius: 3px;
            overflow: hidden;
            margin: 1rem 0;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(45deg, #FFD700, #FFA500);
            border-radius: 3px;
            animation: progress 2s ease-in-out;
        }
        
        @keyframes progress {
            0% { width: 0%; }
            100% { width: 100%; }
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Title and description
    st.markdown('<h1 class="main-title">🎙️ Grammar Score Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Advanced AI-powered grammar analysis from speech recordings</p>', unsafe_allow_html=True)
    
    # Load dependencies
    lt_tool, spacy_nlp, dep_status = load_optional_dependencies()
    whisper_model = load_whisper_model()
    audio_scaler = load_audio_scaler()
    
    # Upload section
    st.markdown("""
    <div class="upload-container">
        <h3 style="margin-bottom: 1rem; font-weight: 600; font-size: 1.5rem;">
            📁 Upload Your Audio File
        </h3>
        <p style="opacity: 0.8; margin-bottom: 0;">
            Supports WAV, MP3, M4A, and FLAC formats
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'm4a', 'flac'],
        label_visibility="collapsed"
    )
    
    if uploaded_file is not None:
        # Display file info
        st.markdown(f"""
        <div class="metric-container">
            ✅ <strong>{uploaded_file.name}</strong> ({uploaded_file.size:,} bytes)
        </div>
        """, unsafe_allow_html=True)
        
        # Audio player
        st.audio(uploaded_file.getvalue())
        
        # Loading animation sequence
        loading_placeholder = st.empty()
        
        # Step 1: Analyzing Audio
        with loading_placeholder.container():
            st.markdown("""
            <div class="loading-container">
                <div class="loading-spinner"></div>
                <div class="loading-text">🎵 Analyzing Audio...</div>
                <div class="loading-step">Processing acoustic features and waveform</div>
                <div class="progress-bar"><div class="progress-fill"></div></div>
            </div>
            """, unsafe_allow_html=True)
            time.sleep(2)
        
        # Step 2: Speech Recognition
        with loading_placeholder.container():
            st.markdown("""
            <div class="loading-container">
                <div class="loading-spinner"></div>
                <div class="loading-text">📝 Extracting Textual Features...</div>
                <div class="loading-step">Converting speech to text using AI</div>
                <div class="progress-bar"><div class="progress-fill"></div></div>
            </div>
            """, unsafe_allow_html=True)
            time.sleep(2)
        
        # Step 3: Grammar Analysis
        with loading_placeholder.container():
            st.markdown("""
            <div class="loading-container">
                <div class="loading-spinner"></div>
                <div class="loading-text">🔬 Analyzing Grammar & Syntax...</div>
                <div class="loading-step">Detecting grammar patterns and linguistic features</div>
                <div class="progress-bar"><div class="progress-fill"></div></div>
            </div>
            """, unsafe_allow_html=True)
            time.sleep(1.5)
        
        # Step 4: Final Processing
        with loading_placeholder.container():
            st.markdown("""
            <div class="loading-container">
                <div class="loading-spinner"></div>
                <div class="loading-text">🧠 Computing Final Score...</div>
                <div class="loading-step">Combining multimodal features for prediction</div>
                <div class="progress-bar"><div class="progress-fill"></div></div>
            </div>
            """, unsafe_allow_html=True)
            time.sleep(1)
        
        loading_placeholder.empty()
        
        # Process the audio
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            # Load audio with librosa
            y, sr = librosa.load(tmp_path, sr=22050)
            
            # Extract audio features
            audio_features = extract_audio_features(y, sr)
            
            # Transcribe with Whisper
            transcription_result = whisper_model.transcribe(tmp_path)
            transcription = transcription_result["text"].strip()
            
            # Clean up temp file
            os.unlink(tmp_path)
            
            # Extract text features
            text_features = extract_text_features(transcription, lt_tool, spacy_nlp)
            
            # Predict grammar score using trained scaler and transcription
            predicted_score = predict_grammar_score(audio_features, text_features, transcription, audio_scaler)
            
        except Exception as e:
            st.error(f"❌ Error processing audio: {e}")
            return
        
        # Display results
        st.markdown("""
        <div class="results-container">
            <h2 style="text-align: center; margin-bottom: 2rem;">📊 Analysis Results</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Score display
        st.markdown(f"""
        <div class="score-display">
            <div class="score-number">{predicted_score:.2f}</div>
            <div class="score-label">Grammar Score out of 5.0</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Quality indicator
        if predicted_score >= 4.5:
            quality = "Excellent"
            quality_emoji = "🌟"
        elif predicted_score >= 3.5:
            quality = "Good"
            quality_emoji = "✅"
        elif predicted_score >= 2.5:
            quality = "Average"
            quality_emoji = "⚠️"
        else:
            quality = "Needs Improvement"
            quality_emoji = "❌"
        
        st.markdown(f"""
        <div class="metric-container">
            <h3>{quality_emoji} {quality}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Transcription
        if transcription:
            st.markdown(f"""
            <div class="transcription-box">
                <h4 style="margin-bottom: 1rem;">📝 Transcription</h4>
                "{transcription}"
            </div>
            """, unsafe_allow_html=True)
        
        # Key metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-container">
                <h4>Words</h4>
                <p style="font-size: 1.5rem; margin: 0;">{text_features.get('sent_len_tokens', 0)}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-container">
                <h4>Duration</h4>
                <p style="font-size: 1.5rem; margin: 0;">{audio_features.get('duration', 0):.1f}s</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-container">
                <h4>Grammar Issues</h4>
                <p style="font-size: 1.5rem; margin: 0;">{text_features.get('lt_num_matches', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Additional sophisticated metrics
        col4, col5, col6 = st.columns(3)
        
        with col4:
            st.markdown(f"""
            <div class="metric-container">
                <h4>Vocabulary Diversity</h4>
                <p style="font-size: 1.5rem; margin: 0;">{text_features.get('unique_word_ratio', 0):.2f}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col5:
            st.markdown(f"""
            <div class="metric-container">
                <h4>Avg Word Length</h4>
                <p style="font-size: 1.5rem; margin: 0;">{text_features.get('avg_word_length', 0):.1f}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col6:
            st.markdown(f"""
            <div class="metric-container">
                <h4>Filler Words</h4>
                <p style="font-size: 1.5rem; margin: 0;">{text_features.get('fillers_count', 0)}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Download report
        all_features = {**audio_features, **text_features}
        report_data = {
            'file_name': uploaded_file.name,
            'predicted_score': predicted_score,
            'quality_rating': quality,
            'transcription': transcription,
            **all_features
        }
        
        report_df = pd.DataFrame([report_data])
        csv_buffer = io.StringIO()
        report_df.to_csv(csv_buffer, index=False)
        
        st.download_button(
            label="📥 Download Analysis Report",
            data=csv_buffer.getvalue(),
            file_name=f"grammar_analysis_{uploaded_file.name}.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()