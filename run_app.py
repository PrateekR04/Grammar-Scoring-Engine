#!/usr/bin/env python3
"""
Grammar AI Analyzer - Assignment Submission
Run Script for the Grammar Analysis Engine

Author: [Your Name]
Course: [Your Course]
Assignment: Grammar AI Analyzer

Usage:
    python run_app.py
"""

import subprocess
import sys
import os

def main():
    """Run the Grammar AI Analyzer application."""
    
    print("🎙️ Starting Grammar AI Analyzer...")
    print("=" * 50)
    
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    try:
        # Run the Streamlit application
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "streamlit_app.py",
            "--server.headless=true",
            "--server.port=8501"
        ])
    except KeyboardInterrupt:
        print("\n\n✅ Application stopped by user.")
    except Exception as e:
        print(f"\n❌ Error running application: {e}")
        print("\n📋 Please ensure all dependencies are installed:")
        print("   pip install -r requirements.txt")
        print("   python -m spacy download en_core_web_sm")

if __name__ == "__main__":
    main()