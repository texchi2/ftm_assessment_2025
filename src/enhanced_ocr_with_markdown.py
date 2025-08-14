#!/usr/bin/env python3
"""
Enhanced OCR Verification System with Markdown Export
Exports comprehensive results in Markdown format
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import json
from typing import Dict, List, Any
from dataclasses import dataclass

class MarkdownReportGenerator:
    """Generate comprehensive Markdown reports from OCR results"""
    
    def __init__(self, output_dir: str = "data/output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def generate_scoring_explanation(self) -> str:
        """Generate explanation of scoring columns"""
        explanation = """
## 📊 Understanding the Scoring Results

### Column Explanations:

| Column | Description | Example | Calculation |
|--------|-------------|---------|-------------|
| **Candidate ID** | Unique identifier for each test taker | 2025-60050 | Extracted from test sheet |
| **Correct** | Number of questions answered correctly | 44 | Count of matching answers |
| **Score** | Calculated total score | 88 | Correct × 2 points |
| **Marked** | Score written by human markers | 88 | From manual scoring |
| **Discrepancy** | Difference between marked and calculated | 0 | Marked - Calculated |

### Discrepancy Interpretation:

- **Discrepancy = 0** ✅ Perfect match - human marking agrees with OCR
- **Discrepancy > 0** ⚠️ Human marked higher - possible OCR miss or marking error  
- **Discrepancy < 0** ⚠️ Human marked lower - possible addition error in manual scoring
- **Discrepancy ≥ ±4** 🔴 Significant difference - requires manual review

### Example Scenarios:

1. **Ideal Case**: 
   - Correct: 44, Score: 88, Marked: 88, Discrepancy: 0
   - ✅ No issues, scoring is accurate

2. **OCR Error Case**:
   - Correct: 42, Score: 84, Marked: 88, Discrepancy: +4
   - ⚠️ OCR might have misread 2 answers

3. **Human Error Case**:
   - Correct: 45, Score: 90, Marked: 86, Discrepancy: -4
   - ⚠️ Manual calculation might be wrong
"""
        return explanation
    
    def generate_markdown_report(self, 
                                ocr_errors: List,
                                scoring_results: List[Dict],
                                verification_results: Dict,
                                accuracy_metrics: Dict) -> str:
        """Generate complete markdown report"""
        
        # Start building the report
        report = f"""# FTM Mathematics Assessment OCR Verification Report
**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**System**: OCR Verification System v2.0

---

## 📋 Executive Summary

- **Total Candidates Processed**: {len(scoring_results)}
- **Total OCR Errors Found**: {len(ocr_errors)}
- **Overall OCR Accuracy**: {accuracy_metrics.get('accuracy_percentage', 0):.2f}%
- **Average Score**: {np.mean([r['calculated_score'] for r in scoring_results]):.1f}/100

---

## 🎯 Scoring Results (Using Corrected Data)

"""
        # Add scoring explanation
        report += self.generate_scoring_explanation()
        
        # Add actual results table
        report += """
---

## 📈 Actual Results

| Candidate ID | Correct Answers | Calculated Score | Marked Score | Discrepancy | Status |
|--------------|-----------------|------------------|--------------|-------------|--------|
"""
        
        for result in scoring_results:
            discrepancy = result.get('discrepancy', 0)
            status = "✅ OK" if abs(discrepancy) <= 2 else "⚠️ Review" if abs(discrepancy) <= 4 else "🔴 Check"
            
            report += f"| {result['candidate_id']} | {result['correct_answers']}/50 | {result['calculated_score']} | {result.get('marked_score', 'N/A')} | {discrepancy:+d} | {status} |\n"
        
        # Add statistics
        scores = [r['calculated_score'] for r in scoring_results]
        report += f"""

### 📊 Score Statistics

| Metric | Value |
|--------|-------|
| **Mean Score** | {np.mean(scores):.1f} |
| **Median Score** | {np.median(scores):.1f} |
| **Highest Score** | {max(scores)} |
| **Lowest Score** | {min(scores)} |
| **Std Deviation** | {np.std(scores):.1f} |
| **Pass Rate (≥60)** | {sum(1 for s in scores if s >= 60)/len(scores)*100:.1f}% |
| **Pass Rate (≥70)** | {sum(1 for s in scores if s >= 70)/len(scores)*100:.1f}% |

---

## 🔍 OCR Error Analysis

### Error Summary by Type

| Error Type | Count | Percentage |
|------------|-------|------------|
"""
        
        # Group errors by type
        error_types = {}
        for error in ocr_errors:
            error_type = error.error_type if hasattr(error, 'error_type') else 'Unknown'
            error_types[error_type] = error_types.get(error_type, 0) + 1
        
        total_errors = len(ocr_errors) if ocr_errors else 1
        for error_type, count in sorted(error_types.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_errors) * 100
            report += f"| {error_type} | {count} | {percentage:.1f}% |\n"
        
        # Add error details by candidate
        report += """

### Error Details by Candidate

| Candidate | Page | Field | OCR Value | Correct Value | Error Type |
|-----------|------|-------|-----------|---------------|------------|
"""
        
        for error in ocr_errors[:20]:  # Show first 20 errors
            report += f"| {error.candidate_id} | {error.page} | {error.field} | {error.ocr_value} | {error.correct_value} | {error.error_type} |\n"
        
        if len(ocr_errors) > 20:
            report += f"\n*... and {len(ocr_errors) - 20} more errors*\n"
        
        # Add accuracy metrics
        report += f"""

---

## 📉 Accuracy Metrics

| Metric | Value |
|--------|-------|
| **Total Fields Processed** | {accuracy_metrics.get('total_fields', 0)} |
| **Total Errors** | {accuracy_metrics.get('total_errors', 0)} |
| **Overall Accuracy** | {accuracy_metrics.get('accuracy_percentage', 0):.2f}% |
| **Error Rate** | {accuracy_metrics.get('error_rate', 0):.2f}% |

### Accuracy by Page

| Page | Errors | Error Rate |
|------|--------|------------|
"""
        
        errors_by_page = accuracy_metrics.get('errors_by_page', {})
        for page in sorted(errors_by_page.keys()):
            count = errors_by_page[page]
            rate = (count / 52) * 100  # 52 fields per page
            report += f"| Page {page} | {count} | {rate:.1f}% |\n"
        
        # Add recommendations
        report += """

---

## 💡 Recommendations

### Based on Error Analysis:

1. **High Priority Reviews** (Discrepancy ≥ 4 points):
"""
        
        high_priority = [r for r in scoring_results if abs(r.get('discrepancy', 0)) >= 4]
        if high_priority:
            for candidate in high_priority:
                report += f"   - {candidate['candidate_id']}: {candidate.get('discrepancy', 0):+d} points difference\n"
        else:
            report += "   - None identified\n"
        
        report += """

2. **OCR Improvement Areas**:
"""
        
        # Identify top error patterns
        top_errors = sorted(error_types.items(), key=lambda x: x[1], reverse=True)[:3]
        for error_type, count in top_errors:
            if 'Digit_Confusion' in error_type:
                report += f"   - Digit confusion errors ({count} occurrences) - Increase scan resolution\n"
            elif 'Missing_Negative' in error_type:
                report += f"   - Missing negative signs ({count} occurrences) - Adjust contrast settings\n"
            elif 'Decimal' in error_type:
                report += f"   - Decimal point errors ({count} occurrences) - Use higher DPI scanning\n"
            else:
                report += f"   - {error_type} ({count} occurrences)\n"
        
        report += """

3. **Process Improvements**:
   - Scan at 600 DPI for better accuracy
   - Review all negative number answers
   - Double-check decimal answers
   - Verify all candidate IDs

---

## 📊 Question Difficulty Analysis

### Questions Most Frequently Missed

| Question | Success Rate | Difficulty |
|----------|--------------|------------|
"""
        
        # Analyze question performance
        question_performance = {}
        for result in scoring_results:
            if 'details' in result:
                for detail in result['details']:
                    q_num = detail['question']
                    if q_num not in question_performance:
                        question_performance[q_num] = {'correct': 0, 'total': 0}
                    question_performance[q_num]['total'] += 1
                    if detail['is_correct']:
                        question_performance[q_num]['correct'] += 1
        
        # Calculate success rates
        question_stats = []
        for q_num, stats in question_performance.items():
            if stats['total'] > 0:
                success_rate = (stats['correct'] / stats['total']) * 100
                difficulty = 'Easy' if success_rate >= 80 else 'Medium' if success_rate >= 50 else 'Hard'
                question_stats.append((q_num, success_rate, difficulty))
        
        # Show hardest questions
        question_stats.sort(key=lambda x: x[1])
        for q_num, rate, difficulty in question_stats[:10]:
            report += f"| Q{q_num} | {rate:.1f}% | {difficulty} |\n"
        
        # Add footer
        report += f"""

---

## 📁 Files Generated

- `ocr_report_{self.timestamp}.md` - This report
- `scoring_details_{self.timestamp}.csv` - Detailed scoring data
- `ocr_errors_{self.timestamp}.csv` - Complete error log
- `verification_log_{self.timestamp}.json` - Technical verification data

---

## 🔧 System Information

- **OCR Engine**: Tesseract 5.x
- **Processing Date**: {datetime.now().strftime('%Y-%m-%d')}
- **Processing Time**: {datetime.now().strftime('%H:%M:%S')}
- **Platform**: macOS (Apple Silicon M2)
- **Python Version**: 3.11

---

*End of Report - Generated by FTM OCR Verification System v2.0*
"""
        
        return report
    
    def save_markdown_report(self, report_content: str) -> Path:
        """Save markdown report to file"""
        filename = f"ocr_report_{self.timestamp}.md"
        filepath = self.output_dir / filename
        filepath.write_text(report_content)
        return filepath
    
    def export_all_results(self, 
                          ocr_errors: List,
                          scoring_results: List[Dict],
                          verification_results: Dict,
                          accuracy_metrics: Dict) -> Dict[str, Path]:
        """Export all results in multiple formats"""
        
        exported_files = {}
        
        # 1. Generate and save markdown report
        markdown_report = self.generate_markdown_report(
            ocr_errors, scoring_results, verification_results, accuracy_metrics
        )
        exported_files['markdown'] = self.save_markdown_report(markdown_report)
        
        # 2. Export scoring details to CSV
        if scoring_results:
            scoring_df = pd.DataFrame(scoring_results)
            csv_path = self.output_dir / f"scoring_details_{self.timestamp}.csv"
            scoring_df.to_csv(csv_path, index=False)
            exported_files['scoring_csv'] = csv_path
        
        # 3. Export OCR errors to CSV
        if ocr_errors:
            errors_data = []
            for error in ocr_errors:
                errors_data.append({
                    'page': error.page,
                    'candidate_id': error.candidate_id,
                    'field': error.field,
                    'ocr_value': error.ocr_value,
                    'correct_value': error.correct_value,
                    'error_type': error.error_type
                })
            errors_df = pd.DataFrame(errors_data)
            errors_csv = self.output_dir / f"ocr_errors_{self.timestamp}.csv"
            errors_df.to_csv(errors_csv, index=False)
            exported_files['errors_csv'] = errors_csv
        
        # 4. Export verification results to JSON
        json_path = self.output_dir / f"verification_log_{self.timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump({
                'timestamp': self.timestamp,
                'accuracy_metrics': accuracy_metrics,
                'total_candidates': len(scoring_results),
                'total_errors': len(ocr_errors)
            }, f, indent=2)
        exported_files['json'] = json_path
        
        # 5. Create a summary text file
        summary_path = self.output_dir / f"summary_{self.timestamp}.txt"
        with open(summary_path, 'w') as f:
            f.write("FTM OCR VERIFICATION SUMMARY\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Generated: {datetime.now()}\n")
            f.write(f"Candidates: {len(scoring_results)}\n")
            f.write(f"OCR Errors: {len(ocr_errors)}\n")
            f.write(f"Accuracy: {accuracy_metrics.get('accuracy_percentage', 0):.2f}%\n")
            f.write(f"\nFiles generated:\n")
            for file_type, path in exported_files.items():
                f.write(f"  - {path.name}\n")
        exported_files['summary'] = summary_path
        
        return exported_files

# Enhanced main function to integrate with existing OCR system
def enhance_existing_ocr_system():
    """Add markdown export to existing OCR system"""
    
    # This would be integrated into your existing ocr_verification_system.py
    print("""
    ============================================================
    ENHANCED OCR SYSTEM - MARKDOWN EXPORT INTEGRATION
    ============================================================
    
    To integrate this with your existing system:
    
    1. Add this import to your ocr_verification_system.py:
       from markdown_exporter import MarkdownReportGenerator
    
    2. After running verification, add:
       exporter = MarkdownReportGenerator()
       files = exporter.export_all_results(
           ocr_errors, scoring_results, 
           verification_results, accuracy_metrics
       )
    
    3. The markdown report will be saved to data/output/
    
    ============================================================
    """)

# Demonstration with sample data
def demonstrate_markdown_export():
    """Demonstrate markdown export with sample data"""
    
    # Create sample data matching your actual structure
    from dataclasses import dataclass
    
    @dataclass
    class OCRError:
        page: int
        candidate_id: str
        field: str
        ocr_value: str
        correct_value: str
        error_type: str
    
    # Sample OCR errors (from your actual data)
    sample_errors = [
        OCRError(2, "2025-60050", "Q23", "4.5", "2.5", "Digit_Confusion_4_2"),
        OCRError(3, "2025-60025", "ID", "2025-60005", "2025-60025", "ID_Error"),
        OCRError(3, "2025-60025", "Q17", "24", "27", "Digit_Confusion_4_7"),
        OCRError(3, "2025-60025", "Q22", "22", "32", "Digit_Confusion_2_3"),
        OCRError(4, "2025-60069", "Q26", "72", "24", "Major_Error"),
        OCRError(4, "2025-60069", "Q32", "10", "18", "Digit_Confusion_0_8"),
        OCRError(5, "2025-60120", "Q16", "-1", "17", "Missing_Negative_Sign"),
        OCRError(5, "2025-60120", "Q24", "40", "90", "Digit_Missing"),
    ]
    
    # Sample scoring results
    sample_scoring = [
        {
            'candidate_id': '2025-60050',
            'correct_answers': 44,
            'calculated_score': 88,
            'marked_score': 88,
            'discrepancy': 0,
            'details': [{'question': i, 'is_correct': i <= 44, 'points': 2 if i <= 44 else 0} for i in range(1, 51)]
        },
        {
            'candidate_id': '2025-60025',
            'correct_answers': 29,
            'calculated_score': 58,
            'marked_score': 58,
            'discrepancy': 0,
            'details': [{'question': i, 'is_correct': i <= 29, 'points': 2 if i <= 29 else 0} for i in range(1, 51)]
        },
        {
            'candidate_id': '2025-60069',
            'correct_answers': 43,
            'calculated_score': 86,
            'marked_score': 88,
            'discrepancy': 2,
            'details': [{'question': i, 'is_correct': i <= 43, 'points': 2 if i <= 43 else 0} for i in range(1, 51)]
        },
        {
            'candidate_id': '2025-60120',
            'correct_answers': 34,
            'calculated_score': 68,
            'marked_score': 68,
            'discrepancy': 0,
            'details': [{'question': i, 'is_correct': i <= 34, 'points': 2 if i <= 34 else 0} for i in range(1, 51)]
        }
    ]
    
    # Sample accuracy metrics
    sample_metrics = {
        'total_fields': 208,
        'total_errors': 8,
        'accuracy_percentage': 96.15,
        'error_rate': 3.85,
        'errors_by_page': {2: 1, 3: 4, 4: 2, 5: 1}
    }
    
    # Generate report
    exporter = MarkdownReportGenerator()
    files = exporter.export_all_results(
        sample_errors,
        sample_scoring,
        {},
        sample_metrics
    )
    
    print("📁 Files Generated:")
    print("-" * 40)
    for file_type, path in files.items():
        print(f"✅ {file_type}: {path}")
    
    print("\n📄 Markdown Report Preview:")
    print("-" * 40)
    if 'markdown' in files:
        content = files['markdown'].read_text()
        print(content[:1500] + "\n...\n[Report continues]")
    
    return files

if __name__ == "__main__":
    print("=" * 60)
    print("MARKDOWN EXPORT DEMONSTRATION")
    print("=" * 60)
    print()
    
    # Run demonstration
    files = demonstrate_markdown_export()
    
    print("\n" + "=" * 60)
    print("✅ Demonstration Complete!")
    print("=" * 60)
    print("\nTo view the full report:")
    print(f"  1. Open: {files['markdown']}")
    print("  2. Or view in VS Code: code", files['markdown'])
    print("\nTo integrate with your existing system:")
    print("  Copy the MarkdownReportGenerator class to your ocr_verification_system.py")