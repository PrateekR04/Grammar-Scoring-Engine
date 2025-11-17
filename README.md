# 🎙️ Multimodal Grammar Score Prediction Engine

A sophisticated **Streamlit web application** for grammar scoring that combines **audio features** and **text analysis** to predict grammar proficiency scores from speech recordings.

## 🚀 Key Features

- **Multimodal Learning**: Combines acoustic and linguistic features
- **Speech-to-Text**: Uses OpenAI Whisper for accurate transcription
- **Grammar Analysis**: Leverages LanguageTool for error detection
- **Syntactic Analysis**: Uses spaCy for dependency parsing
- **Robust Audio Processing**: MFCC, spectral features, tempo analysis
- **Competition Ready**: Generates submission-format CSV files

## 🏗️ Architecture

### Audio Features (~54 features)
- 20 MFCC coefficients (mean & std)
- 7 Spectral contrast bands (mean & std) 
- Zero crossing rate, spectral centroid, rolloff, bandwidth
- Tempo and duration features

### Text Features (~15 features)
- **Lexical**: Word count, character count, punctuation, filler words
- **Grammar**: LanguageTool error detection and categorization
- **Syntactic**: Dependency parsing complexity metrics

### Model
- Random Forest Regressor optimized for multimodal data
- 300 trees, depth 20, sqrt feature selection
- Trained on combined 60+ dimensional feature vectors

## 📦 Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd Grammar_score_checker.py

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install optional dependencies for enhanced text analysis
pip install language-tool-python spacy
python -m spacy download en_core_web_sm
```

## 🔧 Usage

### 🚀 Quick Start - Streamlit Web App

```bash
# Run the web application
python run_app.py

# Or directly with streamlit
streamlit run streamlit_app.py
```

Then open http://localhost:8501 in your browser!

### 📊 Batch Processing

```python
# Run the complete multimodal pipeline for competition
python run_multimodal_competition.py
```

### 🔬 Core Components

```python
# Import the grammar analyzer functions
from streamlit_app import extract_audio_features, extract_text_features

# Process audio file
audio_features = extract_audio_features(audio_data, sample_rate)
text_features = extract_text_features(transcription)
```

## 📊 Performance

- **Validation RMSE**: ~0.8-1.2 (depending on dataset)
- **Feature Importance**: Balanced contribution from audio and text
- **Processing Speed**: ~2-3 seconds per audio file
- **Accuracy**: Significantly improved over audio-only baselines

## 🗂️ File Structure

```
├── streamlit_app.py                 # 🎯 Main Streamlit web application
├── run_app.py                       # 🚀 Quick launcher script
├── run_multimodal_competition.py    # 📊 Batch processing pipeline
├── grammar_ai_analyzer.py           # 🔬 Legacy analyzer with UI
├── train_and_evaluate_model.py      # 🏋️ Training utilities
├── requirements.txt                 # 📦 Dependencies
├── README.md                        # 📖 Documentation
└── scripts/                         # 🛠️ Utility scripts
```

## 🎯 Key Files

### 🖥️ Web Application
- **`streamlit_app.py`**: Modern Streamlit web interface with real-time analysis
- **`run_app.py`**: One-click launcher for the web app

### 📊 Analysis & Processing
- **`run_multimodal_competition.py`**: Complete pipeline for batch processing/competition
- **`grammar_ai_analyzer.py`**: Legacy analyzer with built-in Streamlit UI
- **`train_and_evaluate_model.py`**: Model training and evaluation utilities

### 🌟 Web App Features
- **🎵 Real-time Audio Analysis**: Upload and analyze audio files instantly
- **📝 Live Transcription**: Whisper-powered speech-to-text
- **🔬 Multi-modal Visualization**: Audio waveforms, MFCC spectrograms
- **📊 Interactive Results**: Grammar scores, quality ratings, detailed metrics
- **📥 Export Functionality**: Download comprehensive analysis reports
- **🎨 Modern UI**: Beautiful gradient interface with smooth animations

## 🔬 Research & Development

This engine was developed for grammar scoring competitions and represents a novel approach to multimodal speech analysis:

1. **Audio-First**: Captures pronunciation, fluency, and prosodic features
2. **Content-Aware**: Understands what was actually said
3. **Grammar-Explicit**: Directly analyzes grammatical errors
4. **Complexity-Sensitive**: Measures syntactic sophistication

## 📈 Future Enhancements

- [ ] Transformer-based text encoding
- [ ] Deep audio feature extraction (wav2vec2, etc.)
- [ ] Multi-task learning (grammar + fluency + pronunciation)
- [ ] Real-time scoring capabilities
- [ ] Multi-language support

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Feature engineering for specific languages
- Model architecture enhancements
- Performance optimizations
- Additional linguistic analysis

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenAI Whisper for speech-to-text capabilities
- LanguageTool for grammar analysis
- spaCy for syntactic processing
- librosa for audio feature extraction

---

**Note**: This repository contains the core engine code. Large dataset files and pre-trained models are excluded for GitHub compatibility. See the setup instructions for data preparation.