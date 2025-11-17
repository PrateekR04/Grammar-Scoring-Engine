# 🎙️ Grammar Scoring Engine

A sophisticated **AI-powered web application** for analyzing grammar quality from speech recordings using advanced multimodal analysis. This engine combines audio processing with speech-to-text transcription to provide comprehensive grammar scoring.

![Grammar Score Predictor](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)
![Python](https://img.shields.io/badge/Python-3.12+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Features

### 🎨 **Modern Web Interface**
- **Beautiful gradient UI** with glass-morphism design
- **Smooth animations** and loading sequences
- **Responsive layout** that works on all devices
- **Interactive visualizations** of analysis results

### 🧠 **Advanced AI Analysis**
- **Multimodal Processing**: Combines audio + text features
- **Real-time Transcription**: Powered by OpenAI Whisper
- **Grammar Detection**: Advanced error pattern recognition
- **Semantic Analysis**: Understands meaning and context
- **Syntactic Evaluation**: Analyzes sentence complexity

### 🔬 **Sophisticated Scoring Algorithm**
- **60+ Audio Features**: MFCC, spectral analysis, prosody
- **15+ Text Features**: Grammar, vocabulary, fluency metrics
- **Trained ML Components**: Uses Common Voice dataset scaler
- **Manual Pattern Detection**: Catches specific grammar errors
- **Contextual Scoring**: Focus on quality over quantity

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/PrateekR04/Grammar-Scoring-Engine.git
   cd Grammar-Scoring-Engine
   ```

2. **Set up virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install optional dependencies** (for enhanced analysis)
   ```bash
   pip install language-tool-python spacy
   python -m spacy download en_core_web_sm
   ```

5. **Launch the application**
   ```bash
   python run_app.py
   ```

6. **Open in browser**
   - Navigate to `http://localhost:8501`
   - Upload an audio file and get instant analysis!

## 🎯 How It Works

### 1. **Audio Upload**
- Supports WAV, MP3, M4A, FLAC formats
- Real-time processing with progress indicators

### 2. **Multimodal Analysis Pipeline**
```
Audio File → Feature Extraction → Transcription → Text Analysis → Score Fusion
     ↓              ↓                  ↓             ↓              ↓
  Librosa       60+ Audio         Whisper      Grammar/Syntax   Final Score
 Processing     Features          AI Model      Analysis        (1.0-5.0)
```

### 3. **Feature Extraction**
#### **🎵 Audio Features (60+)**
- **MFCC Coefficients**: 20 features (pronunciation clarity)
- **Spectral Contrast**: 7 bands (voice quality)
- **Prosodic Features**: Tempo, rhythm, intonation
- **Quality Metrics**: Zero crossing rate, spectral features

#### **📝 Text Features (15+)**
- **Lexical Analysis**: Word count, vocabulary complexity
- **Grammar Detection**: Error patterns, LanguageTool integration
- **Fluency Metrics**: Filler words, repetition analysis
- **Syntactic Complexity**: Dependency parsing via spaCy

### 4. **Intelligent Scoring**
- **25%** Audio Quality (pronunciation, clarity)
- **35%** Grammar & Fluency 
- **15%** Semantic Richness
- **25%** Grammar Correctness Bonus

## 📊 Sample Results

### Example Analysis Output:
```
Grammar Score: 4.2/5.0 ⭐⭐⭐⭐
Quality: Excellent
Words: 12 | Duration: 5.3s | Grammar Issues: 0
Vocabulary Diversity: 0.92 | Avg Word Length: 4.8
Filler Words: 1
```

### Transcription Example:
```
"Hi, this is Sam. I am a sophomore at New York University 
studying computer science."
```

## 🏗️ Architecture

### **File Structure**
```
Grammar-Scoring-Engine/
├── 🎨 streamlit_app.py          # Main web application
├── 🚀 run_app.py               # Application launcher
├── 📦 requirements.txt         # Python dependencies
├── 🔧 scaler.joblib           # Trained ML scaler
├── 📖 README.md                # This documentation
└── 🛡️ .gitignore              # Git exclusions
```

### **Technology Stack**
- **Frontend**: Streamlit with custom CSS
- **Audio Processing**: librosa, soundfile
- **Speech Recognition**: OpenAI Whisper
- **Text Analysis**: LanguageTool, spaCy
- **Machine Learning**: scikit-learn, joblib
- **Data Processing**: pandas, numpy

## 🎮 Usage Examples

### **Academic Assessment**
Perfect for evaluating:
- Student presentations
- Language learning progress
- Speech therapy sessions
- Interview preparation

### **Professional Applications**
- Meeting quality analysis
- Presentation coaching
- Communication training
- Voice-over evaluation

## 🔧 Configuration

### **Model Settings**
The application uses:
- **Whisper Base Model**: For speech transcription
- **Trained Scaler**: From Common Voice dataset
- **LanguageTool**: For grammar checking
- **spaCy en_core_web_sm**: For syntactic analysis

### **Customization**
You can modify scoring weights in `streamlit_app.py`:
```python
# Scoring distribution
final_score = (score + 
               (audio_score * 0.25) +      # Audio quality
               (text_score * 0.35) +       # Grammar & fluency
               (semantic_score * 0.15) +   # Semantic richness
               (syntax_score * 0.25))      # Grammar correctness
```

## 📈 Performance

### **Processing Speed**
- Audio analysis: ~2-3 seconds per file
- Text processing: ~1 second per transcript
- Total analysis time: ~3-5 seconds

### **Accuracy Highlights**
- **Grammar Error Detection**: Catches patterns like "this is I'm"
- **Semantic Analysis**: Understands context and meaning
- **Robust to Audio Quality**: Works with various recording conditions
- **Length Agnostic**: Scores quality, not quantity

## 🤝 Contributing

We welcome contributions! Areas for improvement:

### **Feature Enhancements**
- [ ] Additional language support
- [ ] Custom model training interface
- [ ] Batch processing capabilities
- [ ] API endpoint creation

### **Technical Improvements**
- [ ] Performance optimization
- [ ] Enhanced visualizations
- [ ] Mobile app version
- [ ] Real-time streaming analysis

### **How to Contribute**
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🐛 Troubleshooting

### **Common Issues**

**Issue**: "Module not found" errors
**Solution**: Install all dependencies with `pip install -r requirements.txt`

**Issue**: Whisper model loading fails
**Solution**: Ensure stable internet connection for initial model download

**Issue**: LanguageTool not working
**Solution**: Install with `pip install language-tool-python`

**Issue**: spaCy model missing
**Solution**: Run `python -m spacy download en_core_web_sm`

### **Performance Tips**
- Use WAV files for best audio quality
- Keep recordings under 30 seconds for optimal processing
- Ensure clear speech for accurate transcription
- Use headset microphone for better audio quality

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **OpenAI Whisper** for speech-to-text capabilities
- **LanguageTool** for grammar checking
- **spaCy** for natural language processing
- **librosa** for audio feature extraction
- **Streamlit** for the beautiful web interface
- **Common Voice Dataset** for model training

## 📞 Contact & Support

- **GitHub Issues**: [Report bugs or request features](https://github.com/PrateekR04/Grammar-Scoring-Engine/issues)
- **Discussions**: [Join community discussions](https://github.com/PrateekR04/Grammar-Scoring-Engine/discussions)

---

<div align="center">
  <strong>🎉 Ready to analyze your speech? Launch the app and discover your grammar score! 🎉</strong>
  <br><br>
  <a href="#-quick-start">Get Started</a> • 
  <a href="#-how-it-works">How It Works</a> • 
  <a href="#-contributing">Contribute</a> • 
  <a href="https://github.com/PrateekR04/Grammar-Scoring-Engine">GitHub</a>
</div>