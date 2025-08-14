#!/usr/bin/env python3
"""Test installation"""
import sys
import platform

def test_installation():
    print(f"Platform: {platform.platform()}")
    print(f"Python: {sys.version}")
    print(f"Architecture: {platform.machine()}")
    print()
    
    tests = [
        ("NumPy", "numpy"),
        ("Pandas", "pandas"),
        ("OpenCV", "cv2"),
        ("Pillow", "PIL"),
        ("PyTesseract", "pytesseract"),
    ]
    
    for name, module in tests:
        try:
            exec(f"import {module}")
            print(f"✓ {name}: OK")
        except ImportError as e:
            print(f"✗ {name}: FAILED - {e}")
    
    # Test Tesseract
    try:
        import subprocess
        result = subprocess.run(['tesseract', '--version'], capture_output=True, text=True)
        version = result.stdout.split('\n')[0] if result.stdout else 'Unknown'
        print(f"✓ Tesseract: {version}")
    except:
        print("✗ Tesseract not found")

if __name__ == "__main__":
    test_installation()
