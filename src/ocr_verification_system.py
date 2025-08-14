"""
FTM Garments Swaziland - Mathematics Assessment OCR Verification System
Complete solution with corrected data and dual verification methods
Ready for VS Code / Cursor.ai implementation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from fractions import Fraction
import json
import re
from pathlib import Path
import logging
from datetime import datetime
from enum import Enum

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ocr_verification.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class VerificationMethod(Enum):
    """Verification methods for OCR accuracy"""
    PATTERN_MATCHING = "pattern_matching"
    STATISTICAL_VALIDATION = "statistical_validation"
    CROSS_REFERENCE = "cross_reference"
    RANGE_CHECK = "range_check"

@dataclass
class OCRError:
    """Data class for tracking OCR errors"""
    page: int
    candidate_id: str
    field: str
    ocr_value: Any
    correct_value: Any
    error_type: str
    confidence: float = 0.0

@dataclass
class VerificationResult:
    """Result of OCR verification"""
    method: VerificationMethod
    passed: bool
    confidence: float
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)

class OCRDataCorrector:
    """Handles OCR data correction and verification"""
    
    def __init__(self):
        self.standard_answers = self._initialize_standard_answers()
        self.ocr_errors_found = []
        self.verification_results = []
        
    def _initialize_standard_answers(self) -> Dict[int, float]:
        """Initialize standard answers from page 1"""
        return {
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
    
    def get_raw_ocr_data(self) -> List[Dict]:
        """Get raw OCR data (with errors) - simulates actual OCR output"""
        return [
            {
                'page': 2,
                'id': '2025-60050',
                'marked_score': 88,
                'answers': {
                    1: '11', 2: '6', 3: '40', 4: '6', 5: '9',
                    6: '21', 7: '13', 8: '25', 9: '6', 10: '21',
                    11: '16', 12: '15', 13: '20', 14: '22', 15: '15',
                    16: '-1', 17: '240', 18: '10', 19: '4', 20: '12',
                    21: '18', 22: '22', 23: '4.5',  # ERROR: should be 2.5
                    24: '42', 25: '36',
                    26: '72', 27: '34', 28: '19', 29: '32', 30: '26',
                    31: '10', 32: '18', 33: '54', 34: '15', 35: '8',
                    36: '-2', 37: '-8', 38: '-18', 39: '-48', 40: '2',
                    41: '-21', 42: '-13', 43: '4', 44: '3', 45: '0',
                    46: '0', 47: '-3', 48: '4', 49: '-5', 50: '-11'
                }
            },
            {
                'page': 3,
                'id': '2025-60005',  # ERROR: should be 2025-60025
                'marked_score': 58,
                'answers': {
                    1: '11', 2: '6', 3: '40', 4: '6', 5: '9',
                    6: '31', 7: '13', 8: '25', 9: '6', 10: '21',
                    11: '16', 12: '15', 13: '20', 14: '-9', 15: '15',
                    16: '-1', 17: '24',  # ERROR: should be 27
                    18: '10', 19: '4', 20: '12',
                    21: '18', 22: '22',  # ERROR: should be 32
                    23: '4', 24: '40',   # ERROR: should be 42
                    25: '36',
                    26: '72', 27: '34', 28: '19', 29: '32', 30: '26',
                    31: '-8', 32: '18', 33: '54', 34: '21', 35: '8',
                    36: '-2', 37: '-16', 38: '-54', 39: '-21', 40: '14',
                    41: '-21', 42: '-12',  # ERROR: should be -13
                    43: '-4',   # ERROR: should be -8
                    44: '-21', 45: '-12',
                    46: '-6', 47: '-9', 48: '-18', 
                    49: '-2',   # ERROR: should be -7
                    50: '-29'
                }
            },
            {
                'page': 4,
                'id': '2025-60069',
                'marked_score': 88,
                'answers': {
                    1: '11', 2: '6', 3: '40', 4: '24', 5: '9',
                    6: '21', 7: '13', 8: '25', 9: '6', 10: '21',
                    11: '16', 12: '15', 13: '20', 14: '22', 15: '15',
                    16: '-1', 17: '250', 18: '10', 19: '4', 20: '12',
                    21: '18', 22: '22', 23: '4.5', 24: '42', 25: '36',
                    26: '72',  # ERROR: should be 24
                    27: '34', 28: '26', 29: '32', 30: '26',
                    31: '-10', 32: '10',  # ERROR: should be 18
                    33: '54', 34: '14', 35: '8',
                    36: '-2', 37: '-8', 38: '-18', 39: '3', 40: '2',
                    41: '-21', 42: '-3', 43: '4', 44: '3', 45: '0',
                    46: '0', 47: '-3', 48: '12', 49: '-5', 50: '-11'
                }
            },
            {
                'page': 5,
                'id': '2025-60110',  # ERROR: should be 2025-60120
                'marked_score': 68,
                'answers': {
                    1: '12', 2: '12', 3: '40', 4: '4', 5: '9',
                    6: '21', 7: '14', 8: '25', 
                    9: '22.5',  # ERROR: should be 27.3
                    10: '21',
                    11: '16', 12: '33', 13: '20', 14: '22', 15: '15',
                    16: '-1',   # ERROR: should be 17
                    17: '250', 18: '10', 19: '4', 20: '12',
                    21: '18', 22: '22', 23: '4.5', 
                    24: '40',   # ERROR: should be 90
                    25: '36',
                    26: '12', 27: '34', 28: '19', 29: '32', 30: '26',
                    31: '10', 32: '20', 33: '54', 34: '15', 35: '8',
                    36: '-2', 37: '-8', 38: '18', 39: '3', 40: '2',
                    41: '-21', 42: '-3', 43: '4', 44: '6', 45: '0',
                    46: '0', 47: '3', 48: '-15', 
                    49: '-3',   # ERROR: should be -5
                    50: '-11'   # ERROR: should be -1
                }
            }
        ]
    
    def get_corrected_data(self) -> List[Dict]:
        """Get manually corrected data for verification"""
        return [
            {
                'page': 2,
                'id': '2025-60050',
                'marked_score': 88,
                'answers': {
                    1: '11', 2: '6', 3: '40', 4: '6', 5: '9',
                    6: '21', 7: '13', 8: '25', 9: '6', 10: '21',
                    11: '16', 12: '15', 13: '20', 14: '22', 15: '15',
                    16: '-1', 17: '240', 18: '10', 19: '4', 20: '12',
                    21: '18', 22: '22', 23: '2.5',  # CORRECTED
                    24: '42', 25: '36',
                    26: '72', 27: '34', 28: '19', 29: '32', 30: '26',
                    31: '10', 32: '18', 33: '54', 34: '15', 35: '8',
                    36: '-2', 37: '-8', 38: '-18', 39: '-48', 40: '2',
                    41: '-21', 42: '-13', 43: '4', 44: '3', 45: '0',
                    46: '0', 47: '-3', 48: '4', 49: '-5', 50: '-11'
                }
            },
            {
                'page': 3,
                'id': '2025-60025',  # CORRECTED
                'marked_score': 58,
                'answers': {
                    1: '11', 2: '6', 3: '40', 4: '6', 5: '9',
                    6: '31', 7: '13', 8: '25', 9: '6', 10: '21',
                    11: '16', 12: '15', 13: '20', 14: '-9', 15: '15',
                    16: '-1', 17: '27',  # CORRECTED
                    18: '10', 19: '4', 20: '12',
                    21: '18', 22: '32',  # CORRECTED
                    23: '4', 24: '42',   # CORRECTED
                    25: '36',
                    26: '72', 27: '34', 28: '19', 29: '32', 30: '26',
                    31: '-8', 32: '18', 33: '54', 34: '21', 35: '8',
                    36: '-2', 37: '-16', 38: '-54', 39: '-21', 40: '14',
                    41: '-21', 42: '-13',  # CORRECTED
                    43: '-8',   # CORRECTED
                    44: '-21', 45: '-12',
                    46: '-6', 47: '-9', 48: '-18', 
                    49: '-7',   # CORRECTED
                    50: '-29'
                }
            },
            {
                'page': 4,
                'id': '2025-60069',
                'marked_score': 88,
                'answers': {
                    1: '11', 2: '6', 3: '40', 4: '24', 5: '9',
                    6: '21', 7: '13', 8: '25', 9: '6', 10: '21',
                    11: '16', 12: '15', 13: '20', 14: '22', 15: '15',
                    16: '-1', 17: '250', 18: '10', 19: '4', 20: '12',
                    21: '18', 22: '22', 23: '4.5', 24: '42', 25: '36',
                    26: '24',  # CORRECTED
                    27: '34', 28: '26', 29: '32', 30: '26',
                    31: '-10', 32: '18',  # CORRECTED
                    33: '54', 34: '14', 35: '8',
                    36: '-2', 37: '-8', 38: '-18', 39: '3', 40: '2',
                    41: '-21', 42: '-3', 43: '4', 44: '3', 45: '0',
                    46: '0', 47: '-3', 48: '12', 49: '-5', 50: '-11'
                }
            },
            {
                'page': 5,
                'id': '2025-60120',  # CORRECTED
                'marked_score': 68,
                'answers': {
                    1: '12', 2: '12', 3: '40', 4: '4', 5: '9',
                    6: '21', 7: '14', 8: '25', 
                    9: '27.3',  # CORRECTED
                    10: '21',
                    11: '16', 12: '33', 13: '20', 14: '22', 15: '15',
                    16: '17',   # CORRECTED
                    17: '250', 18: '10', 19: '4', 20: '12',
                    21: '18', 22: '22', 23: '4.5', 
                    24: '90',   # CORRECTED
                    25: '36',
                    26: '12', 27: '34', 28: '19', 29: '32', 30: '26',
                    31: '10', 32: '20', 33: '54', 34: '15', 35: '8',
                    36: '-2', 37: '-8', 38: '18', 39: '3', 40: '2',
                    41: '-21', 42: '-3', 43: '4', 44: '6', 45: '0',
                    46: '0', 47: '3', 48: '-15', 
                    49: '-5',   # CORRECTED
                    50: '-1'    # CORRECTED
                }
            }
        ]
    
    def verify_method_1_pattern_matching(self, data: Dict) -> VerificationResult:
        """
        Method 1: Pattern Matching Verification
        Checks if data follows expected patterns
        """
        result = VerificationResult(
            method=VerificationMethod.PATTERN_MATCHING,
            passed=True,
            confidence=1.0
        )
        
        # Check candidate ID pattern (2025-6XXXX)
        id_pattern = r'^2025-6\d{4}$'
        if not re.match(id_pattern, data['id']):
            result.passed = False
            result.confidence *= 0.5
            result.issues.append(f"Invalid ID format: {data['id']}")
            result.suggestions.append(f"ID should match pattern 2025-6XXXX")
        
        # Check marked score (0-100)
        if not (0 <= data['marked_score'] <= 100):
            result.passed = False
            result.confidence *= 0.7
            result.issues.append(f"Invalid score: {data['marked_score']}")
        
        # Check answer patterns
        for q_num, answer in data['answers'].items():
            # Check for reasonable answer range
            try:
                val = float(answer)
                if abs(val) > 500:  # Unreasonable for these math problems
                    result.confidence *= 0.9
                    result.issues.append(f"Q{q_num}: Unusually large value {val}")
                
                # Check specific patterns for known question types
                if q_num <= 15 and val < -10:  # First 15 questions shouldn't have very negative answers
                    result.confidence *= 0.95
                    result.issues.append(f"Q{q_num}: Unexpected negative value {val}")
                    
            except ValueError:
                result.passed = False
                result.confidence *= 0.8
                result.issues.append(f"Q{q_num}: Non-numeric answer {answer}")
        
        return result
    
    def verify_method_2_statistical_validation(self, all_data: List[Dict], 
                                              candidate_data: Dict) -> VerificationResult:
        """
        Method 2: Statistical Validation
        Compares candidate answers against statistical patterns from all candidates
        """
        result = VerificationResult(
            method=VerificationMethod.STATISTICAL_VALIDATION,
            passed=True,
            confidence=1.0
        )
        
        # Collect all answers for each question across candidates
        question_stats = {}
        for data in all_data:
            for q_num, answer in data['answers'].items():
                if q_num not in question_stats:
                    question_stats[q_num] = []
                try:
                    question_stats[q_num].append(float(answer))
                except ValueError:
                    pass
        
        # Check candidate's answers against statistics
        outliers = []
        for q_num, answer in candidate_data['answers'].items():
            try:
                val = float(answer)
                if q_num in question_stats and len(question_stats[q_num]) > 1:
                    q_values = np.array(question_stats[q_num])
                    mean = np.mean(q_values)
                    std = np.std(q_values)
                    
                    # Check if answer is an outlier (>3 std deviations)
                    if std > 0 and abs(val - mean) > 3 * std:
                        outliers.append((q_num, val, mean, std))
                        result.confidence *= 0.95
                        result.issues.append(
                            f"Q{q_num}: Statistical outlier (value={val:.1f}, "
                            f"mean={mean:.1f}, std={std:.1f})"
                        )
            except ValueError:
                pass
        
        # If too many outliers, flag for review
        if len(outliers) > 5:
            result.passed = False
            result.confidence *= 0.7
            result.suggestions.append("Multiple statistical outliers detected - manual review recommended")
        
        return result
    
    def compare_ocr_with_corrected(self, ocr_data: Dict, corrected_data: Dict) -> List[OCRError]:
        """Compare OCR data with corrected data and identify errors"""
        errors = []
        
        # Check ID
        if ocr_data['id'] != corrected_data['id']:
            errors.append(OCRError(
                page=ocr_data['page'],
                candidate_id=corrected_data['id'],
                field='ID',
                ocr_value=ocr_data['id'],
                correct_value=corrected_data['id'],
                error_type='ID_Error'
            ))
        
        # Check answers
        for q_num in ocr_data['answers']:
            ocr_val = ocr_data['answers'][q_num]
            correct_val = corrected_data['answers'][q_num]
            
            if ocr_val != correct_val:
                # Classify error type
                error_type = self._classify_error_type(ocr_val, correct_val)
                
                errors.append(OCRError(
                    page=ocr_data['page'],
                    candidate_id=corrected_data['id'],
                    field=f'Q{q_num}',
                    ocr_value=ocr_val,
                    correct_value=correct_val,
                    error_type=error_type
                ))
        
        return errors
    
    def _classify_error_type(self, ocr_val: str, correct_val: str) -> str:
        """Classify the type of OCR error"""
        # Check for digit confusion
        digit_pairs = [
            ('0', '6'), ('0', '8'), ('1', '7'), ('2', '7'),
            ('3', '8'), ('3', '5'), ('4', '7'), ('4', '8'), 
            ('4', '9'), ('5', '6'), ('2', '3')
        ]
        
        for d1, d2 in digit_pairs:
            if (d1 in ocr_val and d2 in correct_val) or (d2 in ocr_val and d1 in correct_val):
                return f'Digit_Confusion_{d1}_{d2}'
        
        # Check for sign errors
        if '-' in correct_val and '-' not in ocr_val:
            return 'Missing_Negative_Sign'
        elif '-' not in correct_val and '-' in ocr_val:
            return 'Extra_Negative_Sign'
        
        # Check for decimal errors
        if '.' in ocr_val or '.' in correct_val:
            return 'Decimal_Error'
        
        # Check for major errors
        try:
            ocr_num = float(ocr_val)
            correct_num = float(correct_val)
            if abs(ocr_num - correct_num) > 20:
                return 'Major_Error'
        except:
            pass
        
        return 'Other_Error'
    
    def calculate_ocr_accuracy(self, ocr_errors: List[OCRError], total_fields: int) -> Dict:
        """Calculate OCR accuracy metrics"""
        total_errors = len(ocr_errors)
        accuracy = (total_fields - total_errors) / total_fields * 100
        
        # Group errors by type
        error_types = {}
        for error in ocr_errors:
            if error.error_type not in error_types:
                error_types[error.error_type] = 0
            error_types[error.error_type] += 1
        
        # Group errors by page
        errors_by_page = {}
        for error in ocr_errors:
            if error.page not in errors_by_page:
                errors_by_page[error.page] = 0
            errors_by_page[error.page] += 1
        
        return {
            'total_fields': total_fields,
            'total_errors': total_errors,
            'accuracy_percentage': accuracy,
            'error_types': error_types,
            'errors_by_page': errors_by_page,
            'error_rate': total_errors / total_fields * 100
        }

class MathAssessmentOCRVerifier:
    """Main class for OCR verification and scoring"""
    
    def __init__(self):
        self.corrector = OCRDataCorrector()
        self.ocr_data = []
        self.corrected_data = []
        self.verification_results = []
        self.ocr_errors = []
        
    def run_complete_verification(self):
        """Run complete OCR verification process"""
        print("=" * 80)
        print("FTM GARMENTS - OCR VERIFICATION SYSTEM")
        print("=" * 80)
        print()
        
        # Step 1: Load data
        print("STEP 1: LOADING DATA")
        print("-" * 40)
        self.ocr_data = self.corrector.get_raw_ocr_data()
        self.corrected_data = self.corrector.get_corrected_data()
        print(f"✓ Loaded {len(self.ocr_data)} OCR records")
        print(f"✓ Loaded {len(self.corrected_data)} corrected records")
        print()
        
        # Step 2: Compare OCR with corrected data
        print("STEP 2: OCR ERROR DETECTION")
        print("-" * 40)
        all_errors = []
        for ocr, corrected in zip(self.ocr_data, self.corrected_data):
            errors = self.corrector.compare_ocr_with_corrected(ocr, corrected)
            all_errors.extend(errors)
        
        self.ocr_errors = all_errors
        print(f"✓ Found {len(all_errors)} OCR errors")
        
        # Display errors by page
        errors_by_page = {}
        for error in all_errors:
            if error.page not in errors_by_page:
                errors_by_page[error.page] = []
            errors_by_page[error.page].append(error)
        
        for page, errors in sorted(errors_by_page.items()):
            print(f"\nPage {page} ({len(errors)} errors):")
            for error in errors[:5]:  # Show first 5 errors per page
                print(f"  {error.field}: '{error.ocr_value}' → '{error.correct_value}' ({error.error_type})")
            if len(errors) > 5:
                print(f"  ... and {len(errors) - 5} more errors")
        print()
        
        # Step 3: Run dual verification methods
        print("STEP 3: DUAL VERIFICATION METHODS")
        print("-" * 40)
        
        print("\nMethod 1: Pattern Matching Verification")
        for data in self.corrected_data:
            result = self.corrector.verify_method_1_pattern_matching(data)
            self.verification_results.append(result)
            status = "✓ PASSED" if result.passed else "✗ FAILED"
            print(f"  Candidate {data['id']}: {status} (Confidence: {result.confidence:.2f})")
            if result.issues and len(result.issues) <= 3:
                for issue in result.issues:
                    print(f"    - {issue}")
        
        print("\nMethod 2: Statistical Validation")
        for data in self.corrected_data:
            result = self.corrector.verify_method_2_statistical_validation(
                self.corrected_data, data
            )
            self.verification_results.append(result)
            status = "✓ PASSED" if result.passed else "✗ FAILED"
            print(f"  Candidate {data['id']}: {status} (Confidence: {result.confidence:.2f})")
            if result.issues and len(result.issues) <= 3:
                for issue in result.issues[:3]:
                    print(f"    - {issue}")
        print()
        
        # Step 4: Calculate accuracy metrics
        print("STEP 4: OCR ACCURACY METRICS")
        print("-" * 40)
        total_fields = len(self.ocr_data) * 52  # 50 questions + ID + score per candidate
        accuracy_metrics = self.corrector.calculate_ocr_accuracy(all_errors, total_fields)
        
        print(f"Overall Accuracy: {accuracy_metrics['accuracy_percentage']:.2f}%")
        print(f"Error Rate: {accuracy_metrics['error_rate']:.2f}%")
        print(f"Total Errors: {accuracy_metrics['total_errors']} / {accuracy_metrics['total_fields']} fields")
        
        print("\nError Distribution by Type:")
        for error_type, count in sorted(accuracy_metrics['error_types'].items(), 
                                       key=lambda x: x[1], reverse=True):
            percentage = count / accuracy_metrics['total_errors'] * 100
            print(f"  {error_type}: {count} ({percentage:.1f}%)")
        
        print("\nError Distribution by Page:")
        for page in sorted(accuracy_metrics['errors_by_page'].keys()):
            count = accuracy_metrics['errors_by_page'][page]
            print(f"  Page {page}: {count} errors")
        print()
        
        # Step 5: Generate recommendations
        print("STEP 5: RECOMMENDATIONS")
        print("-" * 40)
        self._generate_recommendations(accuracy_metrics)
        print()
        
        # Step 6: Export results
        print("STEP 6: EXPORTING RESULTS")
        print("-" * 40)
        self._export_results()
        print()
        
        print("=" * 80)
        print("OCR VERIFICATION COMPLETE")
        print("=" * 80)
    
    def _generate_recommendations(self, metrics: Dict):
        """Generate recommendations based on accuracy metrics"""
        recommendations = []
        
        # Based on error types
        if 'Digit_Confusion' in str(metrics['error_types']):
            recommendations.append("• Increase scan resolution to 600 DPI for better digit recognition")
            recommendations.append("• Apply image sharpening filters before OCR")
        
        if 'Missing_Negative_Sign' in str(metrics['error_types']) or \
           'Extra_Negative_Sign' in str(metrics['error_types']):
            recommendations.append("• Review negative number recognition settings")
            recommendations.append("• Consider separate validation for negative answers")
        
        if metrics['error_rate'] > 10:
            recommendations.append("• Error rate >10% - recommend manual review of all results")
            recommendations.append("• Consider re-scanning with better lighting/contrast")
        
        if metrics['error_rate'] > 5:
            recommendations.append("• Implement double-verification for flagged items")
        
        # Page-specific recommendations
        max_errors_page = max(metrics['errors_by_page'].items(), key=lambda x: x[1])
        if max_errors_page[1] > 5:
            recommendations.append(f"• Page {max_errors_page[0]} has highest errors - may need re-scanning")
        
        print("Recommendations for Improvement:")
        for rec in recommendations:
            print(rec)
        
        if metrics['error_rate'] < 5:
            print("\n✓ Good accuracy! System is ready for production with minimal manual review.")
    
    def _export_results(self):
        """Export verification results to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Export OCR errors to CSV
        if self.ocr_errors:
            errors_df = pd.DataFrame([
                {
                    'Page': e.page,
                    'Candidate_ID': e.candidate_id,
                    'Field': e.field,
                    'OCR_Value': e.ocr_value,
                    'Correct_Value': e.correct_value,
                    'Error_Type': e.error_type
                }
                for e in self.ocr_errors
            ])
            filename = f'ocr_errors_{timestamp}.csv'
            errors_df.to_csv(filename, index=False)
            print(f"✓ OCR errors exported to: {filename}")
        
        # Export verification results to JSON
        verification_data = {
            'timestamp': timestamp,
            'total_candidates': len(self.corrected_data),
            'total_errors': len(self.ocr_errors),
            'verification_results': [
                {
                    'method': r.method.value,
                    'passed': r.passed,
                    'confidence': r.confidence,
                    'issues': r.issues[:5] if r.issues else []
                }
                for r in self.verification_results
            ]
        }
        
        filename = f'verification_results_{timestamp}.json'
        with open(filename, 'w') as f:
            json.dump(verification_data, f, indent=2)
        print(f"✓ Verification results exported to: {filename}")
        
        # Generate summary report
        summary_file = f'ocr_verification_summary_{timestamp}.txt'
        with open(summary_file, 'w') as f:
            f.write("OCR VERIFICATION SUMMARY REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Generated: {timestamp}\n\n")
            f.write(f"Total Candidates Processed: {len(self.corrected_data)}\n")
            f.write(f"Total OCR Errors Found: {len(self.ocr_errors)}\n")
            f.write(f"Average Errors per Candidate: {len(self.ocr_errors)/len(self.corrected_data):.1f}\n")
            f.write("\nTop Error Types:\n")
            
            error_types = {}
            for error in self.ocr_errors:
                error_types[error.error_type] = error_types.get(error.error_type, 0) + 1
            
            for error_type, count in sorted(error_types.items(), key=lambda x: x[1], reverse=True)[:5]:
                f.write(f"  - {error_type}: {count}\n")
        
        print(f"✓ Summary report exported to: {summary_file}")

# Scoring functionality with corrected data
class MathAssessmentScorer:
    """Scoring system using corrected OCR data"""
    
    def __init__(self):
        self.corrector = OCRDataCorrector()
        self.standard_answers = self.corrector.standard_answers
        
    def score_candidate(self, candidate_data: Dict) -> Dict:
        """Score a candidate using corrected data"""
        correct_count = 0
        details = []
        
        for q_num in range(1, 51):
            candidate_ans = candidate_data['answers'].get(q_num, '')
            standard_ans = self.standard_answers.get(q_num)
            
            # Parse answer
            try:
                if '/' in str(candidate_ans):
                    cand_val = float(Fraction(str(candidate_ans)))
                else:
                    cand_val = float(candidate_ans)
            except:
                cand_val = None
            
            # Check if correct
            is_correct = False
            if cand_val is not None and standard_ans is not None:
                is_correct = abs(cand_val - standard_ans) < 0.01
            
            if is_correct:
                correct_count += 1
            
            details.append({
                'question': q_num,
                'candidate_answer': candidate_ans,
                'standard_answer': standard_ans,
                'is_correct': is_correct,
                'points': 2 if is_correct else 0
            })
        
        calculated_score = correct_count * 2
        
        return {
            'candidate_id': candidate_data['id'],
            'correct_answers': correct_count,
            'calculated_score': calculated_score,
            'marked_score': candidate_data.get('marked_score'),
            'discrepancy': candidate_data.get('marked_score', 0) - calculated_score,
            'details': details
        }
    
    def process_all_candidates(self):
        """Process and score all candidates"""
        corrected_data = self.corrector.get_corrected_data()
        results = []
        
        print("\nSCORING RESULTS (Using Corrected Data):")
        print("-" * 60)
        print(f"{'Candidate ID':<15} {'Correct':<10} {'Score':<10} {'Marked':<10} {'Discrepancy':<12}")
        print("-" * 60)
        
        for candidate in corrected_data:
            result = self.score_candidate(candidate)
            results.append(result)
            
            print(f"{result['candidate_id']:<15} "
                  f"{result['correct_answers']:<10} "
                  f"{result['calculated_score']:<10} "
                  f"{result['marked_score']:<10} "
                  f"{result['discrepancy']:>+12}")
        
        print("-" * 60)
        
        # Statistics
        scores = [r['calculated_score'] for r in results]
        print(f"\nStatistics:")
        print(f"  Mean Score: {np.mean(scores):.1f}")
        print(f"  Median Score: {np.median(scores):.1f}")
        print(f"  Std Dev: {np.std(scores):.1f}")
        print(f"  Min/Max: {min(scores)}/{max(scores)}")
        
        return results

def main():
    """Main execution function for VS Code / Cursor.ai"""
    print("\n" + "="*80)
    print(" FTM GARMENTS SWAZILAND - MATHEMATICS ASSESSMENT")
    print(" OCR Verification & Scoring System v2.0")
    print("="*80 + "\n")
    
    # Create output directory
    output_dir = Path("assessment_output")
    output_dir.mkdir(exist_ok=True)
    
    # Run OCR verification
    verifier = MathAssessmentOCRVerifier()
    verifier.run_complete_verification()
    
    print("\n" + "="*80)
    print(" SCORING WITH CORRECTED DATA")
    print("="*80 + "\n")
    
    # Run scoring with corrected data
    scorer = MathAssessmentScorer()
    scoring_results = scorer.process_all_candidates()
    
    print("\n✓ All processing complete!")
    print(f"✓ Results saved to: {output_dir}/")
    print("\nFor VS Code/Cursor.ai: All functions are ready for interactive use.")
    print("You can now call individual functions or modify the workflow as needed.")

if __name__ == "__main__":
    main()