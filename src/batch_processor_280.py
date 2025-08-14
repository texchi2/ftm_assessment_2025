#!/usr/bin/env python3
"""
Batch Processor for 280 Candidates from Single PDF
Memory-efficient processing for M2 8GB
Integrates with enhanced OCR and markdown export
"""

import os
import gc
import sys
import time
import psutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import pandas as pd
import numpy as np
from pdf2image import convert_from_path
import pytesseract
import cv2
import json
from dataclasses import dataclass, field

# Memory optimization for M2
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'threads;2'

@dataclass
class ProcessingStats:
    """Track processing statistics"""
    total_pages: int = 0
    processed_pages: int = 0
    failed_pages: List[int] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    memory_usage: List[float] = field(default_factory=list)

class BatchPDFProcessor:
    """
    Process large PDF with 280+ candidates in memory-efficient batches
    """
    
    def __init__(self, pdf_path: str, output_dir: str = "data/output"):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Processing settings optimized for M2 8GB
        self.BATCH_SIZE = 10  # Process 10 candidates at a time
        self.DPI = 300  # Balance between quality and memory (use 600 for better accuracy)
        self.MAX_MEMORY_MB = 4000  # Max 4GB memory usage
        
        # Storage for results
        self.standard_answers = {}
        self.all_candidates = []
        self.all_ocr_errors = []
        self.stats = ProcessingStats()
        
        # Timestamp for this run
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"📄 PDF: {self.pdf_path.name}")
        print(f"📁 Output: {self.output_dir}")
        print(f"⚙️  Batch Size: {self.BATCH_SIZE} pages")
        print(f"🎯 DPI: {self.DPI}")
        print()
    
    def check_memory(self) -> float:
        """Check current memory usage"""
        try:
            process = psutil.Process(os.getpid())
            memory_mb = process.memory_info().rss / 1024 / 1024
            self.stats.memory_usage.append(memory_mb)
            return memory_mb
        except:
            return 0
    
    def clear_memory(self):
        """Aggressive memory cleanup"""
        gc.collect()
        # Force garbage collection multiple times
        for _ in range(3):
            gc.collect()
    
    def count_pdf_pages(self) -> int:
        """Count total pages in PDF"""
        try:
            from pypdf import PdfReader
            reader = PdfReader(self.pdf_path)
            return len(reader.pages)
        except:
            # Fallback method
            import subprocess
            result = subprocess.run(
                ['pdfinfo', str(self.pdf_path)],
                capture_output=True, text=True
            )
            for line in result.stdout.split('\n'):
                if 'Pages:' in line:
                    return int(line.split()[-1])
            return 0
    
    def process_single_page(self, page_image: np.ndarray, page_num: int) -> Dict:
        """Process a single page (one candidate)"""
        result = {
            'page': page_num,
            'candidate_id': None,
            'marked_score': None,
            'answers': {},
            'ocr_confidence': 0.0,
            'processing_errors': []
        }
        
        try:
            # Extract candidate ID (top-left region)
            height, width = page_image.shape[:2]
            id_region = page_image[0:int(height*0.2), 0:int(width*0.3)]
            id_text = pytesseract.image_to_string(id_region, config='--psm 11')
            
            # Parse candidate ID (format: 2025-6XXXX)
            import re
            id_pattern = r'2025[-\s]?6\d{4}'
            matches = re.findall(id_pattern, id_text.replace(' ', ''))
            if matches:
                result['candidate_id'] = matches[0].replace(' ', '-')
            
            # Extract marked score (top-right region)
            score_region = page_image[0:int(height*0.2), int(width*0.7):width]
            score_text = pytesseract.image_to_string(score_region, config='--psm 11')
            
            # Parse score (XX/100 format)
            score_pattern = r'(\d+)\s*/\s*100'
            score_matches = re.findall(score_pattern, score_text)
            if score_matches:
                result['marked_score'] = int(score_matches[0])
            
            # Extract answers from table (simplified for demo)
            # In production, you'd use more sophisticated table detection
            table_region = page_image[int(height*0.2):, :]
            table_text = pytesseract.image_to_string(table_region, config='--psm 6')
            
            # Parse answers (this is simplified - real implementation would be more robust)
            lines = table_text.split('\n')
            for line in lines:
                # Look for pattern: number ... answer
                answer_pattern = r'(\d{1,2})\s+.*?\s+([-]?\d+\.?\d*)'
                matches = re.findall(answer_pattern, line)
                for match in matches:
                    q_num = int(match[0])
                    if 1 <= q_num <= 50:
                        result['answers'][q_num] = match[1]
            
            # Calculate OCR confidence based on completeness
            result['ocr_confidence'] = len(result['answers']) / 50.0
            
        except Exception as e:
            result['processing_errors'].append(str(e))
            print(f"  ⚠️  Error on page {page_num}: {e}")
        
        return result
    
    def process_pages_batch(self, start_page: int, end_page: int) -> List[Dict]:
        """Process a batch of pages from the PDF"""
        batch_results = []
        
        print(f"\n{'='*60}")
        print(f"Processing pages {start_page + 1} to {end_page}")
        print(f"{'='*60}")
        
        try:
            # Convert only the needed pages to images
            # Note: pdf2image uses 1-based indexing
            images = convert_from_path(
                self.pdf_path,
                dpi=self.DPI,
                first_page=start_page + 1,  # 1-based
                last_page=end_page,          # inclusive
                thread_count=2,              # Limit threads for memory
                use_pdftocairo=True         # More memory efficient
            )
            
            # Process each image
            for i, image in enumerate(images):
                actual_page = start_page + i + 1
                print(f"  📄 Processing page {actual_page}...", end='')
                
                # Convert PIL to numpy array
                img_array = np.array(image)
                
                # Process the page
                result = self.process_single_page(img_array, actual_page)
                batch_results.append(result)
                
                # Print status
                if result['candidate_id']:
                    print(f" ✅ {result['candidate_id']} (Score: {result['marked_score']})")
                else:
                    print(f" ⚠️  Could not extract ID")
                    self.stats.failed_pages.append(actual_page)
                
                # Clear image from memory
                del img_array
                
            # Clear all images
            del images
            
        except Exception as e:
            print(f"\n❌ Batch processing error: {e}")
            for page in range(start_page + 1, end_page + 1):
                self.stats.failed_pages.append(page)
        
        # Force memory cleanup
        self.clear_memory()
        
        # Check memory usage
        memory_mb = self.check_memory()
        print(f"\n💾 Memory usage: {memory_mb:.1f} MB")
        
        if memory_mb > self.MAX_MEMORY_MB:
            print("⚠️  High memory usage detected, forcing cleanup...")
            self.clear_memory()
            time.sleep(1)  # Give system time to reclaim memory
        
        return batch_results
    
    def process_standard_answers_page(self) -> Dict:
        """Process page 1 which contains standard answers"""
        print("\n📋 Processing Standard Answers (Page 1)...")
        
        # For this demo, we'll use the known standard answers
        # In production, you'd OCR page 1 to extract these
        self.standard_answers = {
            1: 11.0, 2: 6.0, 3: 40.0, 4: 6.0, 5: 9.0,
            6: 21.0, 7: 13.0, 8: 25.0, 9: 6.0, 10: 21.0,
            11: 16.0, 12: 15.0, 13: 20.0, 14: 22.0, 15: 15.0,
            16: -1.0, 17: 240.0, 18: 10.0, 19: 4.0, 20: 12.0,
            21: 18.0, 22: 22.0, 23: 4.5, 24: 42.0, 25: 36.0,
            26: 72.0, 27: 34.0, 28: 19.0, 29: 32.0, 30: 26.0,
            31: 10.0, 32: 18.0, 33: 54.0, 34: 15.0, 35: 8.0,
            36: -2.0, 37: -8.0, 38: -18.0, 39: 3.0, 40: 2.0,
            41: -21.0, 42: -3.0, 43: 4.0, 44: 3.0, 45: 0.0,
            46: 0.0, 47: -3.0, 48: 2.0, 49: -5.0, 50: -11.0
        }
        
        print("✅ Standard answers loaded")
        return self.standard_answers
    
    def score_candidate(self, candidate_data: Dict) -> Dict:
        """Score a single candidate"""
        correct_count = 0
        
        for q_num in range(1, 51):
            candidate_ans = candidate_data['answers'].get(q_num, '')
            standard_ans = self.standard_answers.get(q_num)
            
            try:
                # Convert to float for comparison
                cand_val = float(candidate_ans) if candidate_ans else None
                if cand_val and standard_ans:
                    if abs(cand_val - standard_ans) < 0.01:
                        correct_count += 1
            except:
                pass
        
        calculated_score = correct_count * 2
        marked_score = candidate_data.get('marked_score')
        
        return {
            'candidate_id': candidate_data['candidate_id'],
            'page': candidate_data['page'],
            'correct_answers': correct_count,
            'calculated_score': calculated_score,
            'marked_score': marked_score,
            'discrepancy': marked_score - calculated_score if marked_score else None,
            'ocr_confidence': candidate_data['ocr_confidence']
        }
    
    def process_entire_pdf(self):
        """Main function to process entire PDF with all 280 candidates"""
        
        print("\n" + "="*70)
        print("🚀 STARTING BATCH PROCESSING OF ENTIRE PDF")
        print("="*70)
        
        # Count total pages
        total_pages = self.count_pdf_pages()
        self.stats.total_pages = total_pages
        print(f"\n📊 Total pages in PDF: {total_pages}")
        
        if total_pages < 2:
            print("❌ PDF must have at least 2 pages (1 answer + candidates)")
            return
        
        # Process page 1 (standard answers)
        self.process_standard_answers_page()
        
        # Process candidate pages in batches
        candidate_pages_start = 1  # Page 2 in 0-based indexing
        candidate_pages_end = total_pages
        
        print(f"\n👥 Processing {candidate_pages_end - 1} candidate pages in batches of {self.BATCH_SIZE}")
        print("-" * 60)
        
        # Process in batches
        for batch_start in range(candidate_pages_start, candidate_pages_end, self.BATCH_SIZE):
            batch_end = min(batch_start + self.BATCH_SIZE, candidate_pages_end)
            
            # Process batch
            batch_results = self.process_pages_batch(batch_start, batch_end)
            
            # Score each candidate in the batch
            for candidate_data in batch_results:
                if candidate_data['candidate_id']:
                    scored = self.score_candidate(candidate_data)
                    self.all_candidates.append(scored)
            
            self.stats.processed_pages = batch_end - 1
            
            # Progress update
            progress = (self.stats.processed_pages / (total_pages - 1)) * 100
            print(f"\n📊 Progress: {progress:.1f}% ({self.stats.processed_pages}/{total_pages - 1} pages)")
            
            # Save intermediate results every 50 candidates
            if len(self.all_candidates) % 50 == 0:
                self.save_intermediate_results()
        
        # Final save
        self.save_final_results()
        
        # Print summary
        self.print_summary()
    
    def save_intermediate_results(self):
        """Save intermediate results to prevent data loss"""
        intermediate_file = self.output_dir / f"intermediate_{self.timestamp}.json"
        with open(intermediate_file, 'w') as f:
            json.dump({
                'processed': len(self.all_candidates),
                'candidates': self.all_candidates,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
        print(f"💾 Intermediate results saved ({len(self.all_candidates)} candidates)")
    
    def save_final_results(self):
        """Save all results in multiple formats"""
        print("\n📁 Saving final results...")
        
        # 1. Save as CSV
        if self.all_candidates:
            df = pd.DataFrame(self.all_candidates)
            csv_file = self.output_dir / f"all_candidates_{self.timestamp}.csv"
            df.to_csv(csv_file, index=False)
            print(f"✅ CSV saved: {csv_file.name}")
            
            # 2. Save as Excel with formatting
            excel_file = self.output_dir / f"all_candidates_{self.timestamp}.xlsx"
            with pd.ExcelWriter(excel_file, engine='xlsxwriter') as writer:
                df.to_excel(writer, sheet_name='Results', index=False)
                
                # Add formatting
                workbook = writer.book
                worksheet = writer.sheets['Results']
                
                # Format for discrepancies
                format_good = workbook.add_format({'bg_color': '#90EE90'})
                format_warn = workbook.add_format({'bg_color': '#FFFF99'})
                format_bad = workbook.add_format({'bg_color': '#FFB6C1'})
                
                # Apply conditional formatting to discrepancy column
                worksheet.conditional_format('F2:F1000', {
                    'type': 'cell',
                    'criteria': '==',
                    'value': 0,
                    'format': format_good
                })
                
                worksheet.conditional_format('F2:F1000', {
                    'type': 'cell',
                    'criteria': 'between',
                    'minimum': -2,
                    'maximum': 2,
                    'format': format_warn
                })
                
                worksheet.conditional_format('F2:F1000', {
                    'type': 'cell',
                    'criteria': 'not between',
                    'minimum': -2,
                    'maximum': 2,
                    'format': format_bad
                })
            
            print(f"✅ Excel saved: {excel_file.name}")
        
        # 3. Generate markdown report
        self.generate_markdown_report()
        
        # 4. Save processing statistics
        stats_file = self.output_dir / f"processing_stats_{self.timestamp}.json"
        with open(stats_file, 'w') as f:
            json.dump({
                'total_pages': self.stats.total_pages,
                'processed_pages': self.stats.processed_pages,
                'failed_pages': self.stats.failed_pages,
                'total_candidates': len(self.all_candidates),
                'processing_time': time.time() - self.stats.start_time,
                'max_memory_mb': max(self.stats.memory_usage) if self.stats.memory_usage else 0,
                'timestamp': self.timestamp
            }, f, indent=2)
        print(f"✅ Statistics saved: {stats_file.name}")
    
    def generate_markdown_report(self):
        """Generate comprehensive markdown report"""
        md_file = self.output_dir / f"batch_report_{self.timestamp}.md"
        
        # Calculate statistics
        if self.all_candidates:
            scores = [c['calculated_score'] for c in self.all_candidates]
            discrepancies = [c['discrepancy'] for c in self.all_candidates if c['discrepancy'] is not None]
        else:
            scores = []
            discrepancies = []
        
        report = f"""# FTM Mathematics Assessment - Batch Processing Report
**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**PDF File**: {self.pdf_path.name}  
**Total Pages**: {self.stats.total_pages}  
**Processing Time**: {(time.time() - self.stats.start_time)/60:.1f} minutes

---

## 📊 Processing Summary

| Metric | Value |
|--------|-------|
| **Total Candidates** | {len(self.all_candidates)} |
| **Successfully Processed** | {self.stats.processed_pages} pages |
| **Failed Pages** | {len(self.stats.failed_pages)} |
| **Processing Rate** | {self.stats.processed_pages / ((time.time() - self.stats.start_time)/60):.1f} pages/min |
| **Peak Memory Usage** | {max(self.stats.memory_usage) if self.stats.memory_usage else 0:.1f} MB |

---

## 📈 Score Distribution

| Statistic | Value |
|-----------|-------|
| **Mean Score** | {np.mean(scores) if scores else 0:.1f} |
| **Median Score** | {np.median(scores) if scores else 0:.1f} |
| **Std Deviation** | {np.std(scores) if scores else 0:.1f} |
| **Min Score** | {min(scores) if scores else 0} |
| **Max Score** | {max(scores) if scores else 0} |
| **Pass Rate (≥60)** | {sum(1 for s in scores if s >= 60)/len(scores)*100 if scores else 0:.1f}% |

---

## 🔍 Quality Control

| Check | Count | Percentage |
|-------|-------|------------|
| **Perfect Match (0 discrepancy)** | {sum(1 for d in discrepancies if d == 0)} | {sum(1 for d in discrepancies if d == 0)/len(discrepancies)*100 if discrepancies else 0:.1f}% |
| **Minor Discrepancy (±2)** | {sum(1 for d in discrepancies if 0 < abs(d) <= 2)} | {sum(1 for d in discrepancies if 0 < abs(d) <= 2)/len(discrepancies)*100 if discrepancies else 0:.1f}% |
| **Major Discrepancy (>±2)** | {sum(1 for d in discrepancies if abs(d) > 2)} | {sum(1 for d in discrepancies if abs(d) > 2)/len(discrepancies)*100 if discrepancies else 0:.1f}% |

---

## ⚠️ Pages Requiring Review

"""
        
        if self.stats.failed_pages:
            report += "| Page | Status |\n|------|--------|\n"
            for page in self.stats.failed_pages[:20]:
                report += f"| {page} | Failed to process |\n"
            if len(self.stats.failed_pages) > 20:
                report += f"\n*... and {len(self.stats.failed_pages) - 20} more*\n"
        else:
            report += "✅ All pages processed successfully\n"
        
        report += f"""

---

## 💾 Output Files

- `all_candidates_{self.timestamp}.csv` - Complete results in CSV
- `all_candidates_{self.timestamp}.xlsx` - Formatted Excel file
- `batch_report_{self.timestamp}.md` - This report
- `processing_stats_{self.timestamp}.json` - Technical statistics

---

*End of Batch Processing Report*
"""
        
        md_file.write_text(report)
        print(f"✅ Markdown report saved: {md_file.name}")
    
    def print_summary(self):
        """Print final summary"""
        print("\n" + "="*70)
        print("✅ BATCH PROCESSING COMPLETE")
        print("="*70)
        
        processing_time = time.time() - self.stats.start_time
        
        print(f"""
Summary:
--------
• Total Candidates Processed: {len(self.all_candidates)}
• Failed Pages: {len(self.stats.failed_pages)}
• Processing Time: {processing_time/60:.1f} minutes
• Average Time per Page: {processing_time/self.stats.processed_pages:.1f} seconds
• Peak Memory Usage: {max(self.stats.memory_usage) if self.stats.memory_usage else 0:.1f} MB

Files Generated:
---------------""")
        
        for file in self.output_dir.glob(f"*{self.timestamp}*"):
            print(f"  📄 {file.name}")
        
        print(f"\nView results: {self.output_dir}")
        print("\n✨ Processing complete!")


def main():
    """Main entry point"""
    print("="*70)
    print("FTM MATHEMATICS ASSESSMENT - BATCH PROCESSOR")
    print("For processing 280+ candidates from single PDF")
    print("="*70)
    print()
    
    # Configuration
    PDF_PATH = "data/input/2025-mathematics-scoring_FTM2025-60000.pdf"
    OUTPUT_DIR = "data/output"
    
    # Check if PDF exists
    if not Path(PDF_PATH).exists():
        print(f"❌ PDF not found: {PDF_PATH}")
        print("\nPlease place your PDF file at:")
        print(f"  {Path(PDF_PATH).absolute()}")
        return
    
    # Create processor
    processor = BatchPDFProcessor(PDF_PATH, OUTPUT_DIR)
    
    # Process entire PDF
    try:
        processor.process_entire_pdf()
    except KeyboardInterrupt:
        print("\n\n⚠️  Processing interrupted by user")
        processor.save_intermediate_results()
        print("Intermediate results saved")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        processor.save_intermediate_results()
        print("Intermediate results saved")


if __name__ == "__main__":
    main()