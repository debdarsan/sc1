#!/usr/bin/env python3
"""
PDF Bookmark Debugging Tool
Diagnoses mismatches between content extraction and bookmark generation
"""

import json
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SectionMismatch:
    paragraph_id: str
    extracted_content_section: str
    bookmark_section: str
    content_preview: str
    page_number: int
    confidence: float


class BookmarkDebugger:
    """Debug bookmark generation issues in PDF extraction."""
    
    def __init__(self):
        self.section_patterns = [
            (r'^(\d+)\.(\d+)\s+(.+)', 'numbered_subsection'),  # 3.9 Something
            (r'^(\d+)\.\s+(.+)', 'numbered_section'),          # 3. Something
            (r'^\(([a-z])\)\s+(.+)', 'lettered_subsection'),   # (d) Something
            (r'^\(([ivxIVX]+)\)\s+(.+)', 'roman_subsection'),  # (i) Something
        ]
    
    def extract_section_from_content(self, content: str) -> Optional[str]:
        """Extract section number from paragraph content."""
        # Look for section numbers at the beginning of content
        for pattern, section_type in self.section_patterns:
            match = re.match(pattern, content.strip())
            if match:
                if section_type == 'numbered_subsection':
                    return f"{match.group(1)}.{match.group(2)}"
                elif section_type == 'numbered_section':
                    return match.group(1)
                elif section_type == 'lettered_subsection':
                    return f"({match.group(1)})"
                elif section_type == 'roman_subsection':
                    return f"({match.group(1)})"
        
        # Look for section references within the content
        section_refs = re.findall(r'\b(\d+\.\d+)\b', content)
        if section_refs:
            return section_refs[0]
        
        section_refs = re.findall(r'\b(\d+)\.\s', content)
        if section_refs:
            return section_refs[0]
        
        return None
    
    def extract_bookmark_section(self, paragraph_id: str, section_title: str = None) -> Optional[str]:
        """Extract section from paragraph ID or section title."""
        # From paragraph ID patterns like "section_3_para_1" or "subsection_3_d_para_1"
        section_match = re.search(r'section_(\d+)_para', paragraph_id)
        if section_match:
            return section_match.group(1)
        
        subsection_match = re.search(r'subsection_(\d+)_([a-z]+)_para', paragraph_id)
        if subsection_match:
            return f"{subsection_match.group(1)} ({subsection_match.group(2)})"
        
        # From section title if provided
        if section_title:
            title_match = re.match(r'^(\d+(?:\.\d+)?)\.\s+', section_title)
            if title_match:
                return title_match.group(1)
        
        return None
    
    def analyze_classification_results(self, results_file: str) -> List[SectionMismatch]:
        """Analyze classification results for bookmark mismatches."""
        mismatches = []
        
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
        except FileNotFoundError:
            print(f"Error: Could not find {results_file}")
            return mismatches
        
        for result in results:
            paragraph_id = result.get('paragraph_id', '')
            content_preview = result.get('content_preview', '')
            page_number = result.get('page', 0)
            section_title = result.get('section', '')
            
            # Extract section from content
            content_section = self.extract_section_from_content(content_preview)
            
            # Extract section from bookmark/paragraph ID
            bookmark_section = self.extract_bookmark_section(paragraph_id, section_title)
            
            # Check for mismatch
            if content_section and bookmark_section and content_section != bookmark_section:
                mismatch = SectionMismatch(
                    paragraph_id=paragraph_id,
                    extracted_content_section=content_section,
                    bookmark_section=bookmark_section,
                    content_preview=content_preview[:200] + "..." if len(content_preview) > 200 else content_preview,
                    page_number=page_number,
                    confidence=result.get('final_classification', {}).get('confidence', 0.0)
                )
                mismatches.append(mismatch)
        
        return mismatches
    
    def analyze_extraction_results(self, extraction_file: str) -> Dict:
        """Analyze the original PDF extraction for section parsing issues."""
        try:
            with open(extraction_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"Error: Could not find {extraction_file}")
            return {}
        
        analysis = {
            'total_sections': 0,
            'section_numbering_issues': [],
            'subsection_parsing': [],
            'paragraph_mapping': []
        }
        
        if 'sections' in data:
            for section in data['sections']:
                analysis['total_sections'] += 1
                section_num = section.get('number', 'unnumbered')
                section_title = section.get('title', '')
                
                # Check for paragraphs in section
                if 'paragraphs' in section:
                    for i, para in enumerate(section['paragraphs']):
                        content = para['content']
                        extracted_section = self.extract_section_from_content(content)
                        
                        if extracted_section and extracted_section != str(section_num):
                            analysis['section_numbering_issues'].append({
                                'section_number': section_num,
                                'content_section': extracted_section,
                                'content_preview': content[:150] + "...",
                                'page': para['page_number']
                            })
                
                # Check subsections
                if 'subsections' in section:
                    for subsection in section['subsections']:
                        subsection_num = subsection.get('number', '')
                        analysis['subsection_parsing'].append({
                            'parent_section': section_num,
                            'subsection_number': subsection_num,
                            'title': subsection.get('title', '')
                        })
                        
                        if 'paragraphs' in subsection:
                            for para in subsection['paragraphs']:
                                content = para['content']
                                extracted_section = self.extract_section_from_content(content)
                                
                                if extracted_section:
                                    analysis['paragraph_mapping'].append({
                                        'expected_section': f"{section_num} ({subsection_num})",
                                        'extracted_section': extracted_section,
                                        'content_preview': content[:100] + "...",
                                        'match': extracted_section == f"{section_num}.{subsection_num}" or 
                                               extracted_section == f"({subsection_num})"
                                    })
        
        return analysis
    
    def generate_fix_suggestions(self, mismatches: List[SectionMismatch], extraction_analysis: Dict) -> List[str]:
        """Generate suggestions to fix bookmark issues."""
        suggestions = []
        
        if mismatches:
            suggestions.append("🔧 BOOKMARK MISMATCH FIXES:")
            suggestions.append("1. Update section parsing regex patterns to handle mixed numbering schemes")
            suggestions.append("2. Improve paragraph ID generation to match content-based section numbers")
            suggestions.append("3. Add section number validation during extraction")
            
            # Analyze mismatch patterns
            mismatch_patterns = {}
            for mismatch in mismatches:
                pattern = f"{mismatch.bookmark_section} -> {mismatch.extracted_content_section}"
                mismatch_patterns[pattern] = mismatch_patterns.get(pattern, 0) + 1
            
            if mismatch_patterns:
                suggestions.append("\n📊 COMMON MISMATCH PATTERNS:")
                for pattern, count in sorted(mismatch_patterns.items(), key=lambda x: x[1], reverse=True):
                    suggestions.append(f"   {pattern} ({count} occurrences)")
        
        if extraction_analysis.get('section_numbering_issues'):
            suggestions.append("\n🔍 EXTRACTION ISSUES FOUND:")
            suggestions.append("4. Fix section number extraction in complete_pdf_extractor.py")
            suggestions.append("5. Update parse_section() method to handle decimal subsections (3.9)")
            suggestions.append("6. Improve should_join_lines() logic for section boundaries")
        
        if not mismatches and not extraction_analysis.get('section_numbering_issues'):
            suggestions.append("✅ No obvious bookmark issues detected")
            suggestions.append("💡 Consider checking PDF viewer bookmark generation logic")
        
        return suggestions
    
    def create_fixed_extraction_config(self) -> Dict:
        """Create improved PDF extraction configuration."""
        return {
            "improved_section_patterns": [
                (r'^(\d+)\.(\d+)\s+(.+?)$', 'numbered_decimal_section'),    # 3.9 Content
                (r'^(\d+)\.\s+([A-Z][A-Z\s]+?):\s*(.*?)$', 'numbered_section'),  # 3. TITLE: Content
                (r'^(\d+)\.\s+([A-Z][A-Z\s]+?)\s*$', 'numbered_section_no_colon'),  # 3. TITLE
                (r'^\(([a-z])\)\s+(.+)$', 'lettered_subsection'),          # (d) Content
                (r'^\(([ivxIVX]+)\)\s+(.+)$', 'roman_subsection'),         # (i) Content
                (r'^([A-Z]+)\.\s+(.+)$', 'letter_section'),                # A. Content
            ],
            "section_validation_rules": {
                "require_consistent_numbering": True,
                "validate_decimal_subsections": True,
                "check_parent_child_relationships": True,
                "flag_numbering_gaps": True
            },
            "paragraph_id_generation": {
                "use_content_based_sections": True,
                "prefer_decimal_notation": True,
                "fallback_to_sequence_numbering": True
            }
        }


def main():
    """Run bookmark debugging analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Debug PDF bookmark generation issues')
    parser.add_argument('--classification-results', default='llm_enhanced_classifications_local.json',
                       help='Path to classification results JSON')
    parser.add_argument('--extraction-results', default='result.json',
                       help='Path to PDF extraction results JSON')
    parser.add_argument('--output-report', help='Output diagnostic report file')
    parser.add_argument('--fix-config', action='store_true',
                       help='Generate improved extraction configuration')
    
    args = parser.parse_args()
    
    debugger = BookmarkDebugger()
    
    print("🔍 Analyzing bookmark generation issues...")
    
    # Analyze classification results for mismatches
    print(f"\n📋 Checking classification results: {args.classification_results}")
    mismatches = debugger.analyze_classification_results(args.classification_results)
    
    # Analyze extraction results
    print(f"📄 Checking extraction results: {args.extraction_results}")
    extraction_analysis = debugger.analyze_extraction_results(args.extraction_results)
    
    # Generate report
    report = {
        'bookmark_mismatches': len(mismatches),
        'mismatch_details': [
            {
                'paragraph_id': m.paragraph_id,
                'expected_bookmark': m.bookmark_section,
                'actual_content_section': m.extracted_content_section,
                'content_preview': m.content_preview,
                'page': m.page_number,
                'confidence': m.confidence
            }
            for m in mismatches
        ],
        'extraction_analysis': extraction_analysis,
        'fix_suggestions': debugger.generate_fix_suggestions(mismatches, extraction_analysis)
    }
    
    # Print summary
    print(f"\n📊 BOOKMARK ANALYSIS SUMMARY")
    print(f"=" * 50)
    print(f"Total bookmark mismatches found: {len(mismatches)}")
    print(f"Sections with parsing issues: {len(extraction_analysis.get('section_numbering_issues', []))}")
    print(f"Total sections analyzed: {extraction_analysis.get('total_sections', 0)}")
    
    if mismatches:
        print(f"\n🚨 TOP BOOKMARK MISMATCHES:")
        for i, mismatch in enumerate(mismatches[:5], 1):
            print(f"{i}. {mismatch.paragraph_id}")
            print(f"   Bookmark: {mismatch.bookmark_section} | Content: {mismatch.extracted_content_section}")
            print(f"   Page: {mismatch.page_number} | Preview: {mismatch.content_preview[:100]}...")
            print()
    
    # Print suggestions
    print("\n💡 FIX SUGGESTIONS:")
    for suggestion in report['fix_suggestions']:
        print(suggestion)
    
    # Save detailed report
    if args.output_report:
        with open(args.output_report, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n📝 Detailed report saved to: {args.output_report}")
    
    # Generate improved config
    if args.fix_config:
        config = debugger.create_fixed_extraction_config()
        config_file = 'improved_pdf_extraction_config.json'
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"⚙️ Improved extraction config saved to: {config_file}")


if __name__ == "__main__":
    main()