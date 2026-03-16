# Ollama Performance Pre-loader
# Run this before starting chatbot to pre-load model into memory

import subprocess
import sys

def preload_ollama_model(model_name="gemma3:4b"):
    """Pre-load Ollama model to speed up first query"""
    print(f"Pre-loading Ollama model: {model_name}")
    print("This will take a few seconds...")
    
    try:
        # Run a simple prompt to load model
        # FIX: Use encoding='utf-8' and errors='ignore' untuk Windows
        result = subprocess.run(
            ["ollama", "run", model_name, "hello"],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore',  # Ignore encoding errors
            timeout=30
        )
        
        if result.returncode == 0:
            print(f"\n[OK] Model {model_name} pre-loaded successfully!")
            print("You can now run the chatbot for faster responses.")
            return True
        else:
            print(f"\n[ERROR] Failed to load model")
            if result.stderr:
                print(f"Error: {result.stderr[:200]}")
            return False
    
    except subprocess.TimeoutExpired:
        print("\n[ERROR] Timeout while loading model (>30s)")
        print("Model might be too large or system is slow.")
        return False
    except FileNotFoundError:
        print("\n[ERROR] Ollama not found. Make sure it's installed and in PATH.")
        print("Install from: https://ollama.ai")
        return False
    except Exception as e:
        print(f"\n[ERROR] {e}")
        return False

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "gemma3:4b"
    success = preload_ollama_model(model)
    sys.exit(0 if success else 1)

