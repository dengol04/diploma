import sys
import json
from src.pipeline import analyze_call

def main():
    if len(sys.argv) < 2:
        sys.exit(1)
        
    audio_file_path = sys.argv[1]
    
    try:
        result = analyze_call(audio_file_path)
        print(json.dumps(result, ensure_ascii=False, indent=4))
    except Exception as e:
        sys.exit(1)

if __name__ == "__main__":
    main()