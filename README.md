# FTM Mathematics Assessment OCR System

## Quick Start

1. **Activate virtual environment:**
```bash
source venv/bin/activate
```

2. **Place PDF files in:** `data/input/`

3. **Run OCR verification:**
```bash
python src/ocr_verification_system.py
```

4. **Check results in:** `data/output/`

## VS Code Usage

1. Open project: `code .`
2. Select Python interpreter: `./venv/bin/python`
3. Run with F5 or Debug menu

## Project Structure
```
ftm_assessment_2025/
├── src/                 # Main source code
├── data/
│   ├── input/          # Input PDFs
│   └── output/         # Results
├── config/             # Configuration
├── tests/              # Test scripts
├── logs/               # Log files
└── venv/               # Virtual environment
```

## Memory Optimization
This project is optimized for M2 Macs with 8GB RAM.
Process PDFs in batches of 10 for best performance.
