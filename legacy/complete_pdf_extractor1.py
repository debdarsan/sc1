#!/usr/bin/env python3
"""
Robust PDF extractor that properly joins paragraphs and creates hierarchical structure.
FIXED: Handles decimal subsections (3.9) correctly for consistent bookmarking.
"""

import re, sys
import json
import argparse
import pdfplumber
from typing import List, Dict, Optional, Tuple, Set, Callable
from collections import defaultdict

class PDFParagraphExtractor:
    def __init__(self, pdf_path: str, max_pages: Optional[int] = None, config: Optional[Dict] = None, progress_callback: Optional[Callable] = None):
        self.pdf_path = pdf_path
        self.max_pages = max_pages
        self.progress_callback = progress_callback
        
        # FIXED: Updated section patterns with proper precedence for decimal subsections
        default_config = {
            # Content patterns that indicate continuation, not headers
            'content_patterns': [
                r'^(OR|AND|THE|OF|FROM|TO|IN|WITH|WITHOUT|FOR)\s+',  # Common continuation words
                r'^\([0-9]+\)',  # Numbered lists like (1), (2)
                r'^[a-z]',  # Starts with lowercase
                r'[,;]\s*$',  # Ends with comma or semicolon
            ],
            
            # FIXED: Patterns with proper precedence - decimal subsections FIRST
            'section_patterns': [
                # CRITICAL: Decimal subsections must come before general numbered sections
                (r'^(\d+)\.(\d+)\s+(.+?)$', 'numbered_decimal_subsection'),
                (r'^(\d+)\.(\d+)\s*$', 'numbered_decimal_subsection_no_content'),
                
                # Then regular numbered sections
                (r'^(\d+)\.\s+([A-Z][A-Z\s]+?):\s*(.*?)$', 'numbered_section'),
                (r'^(\d+)\.\s+([A-Z][A-Z\s]+?)\s*$', 'numbered_section_no_colon'),
                
                # Then lettered subsections
                (r'^\(([a-z])\)\s+(.+)$', 'lettered_subsection'),
                (r'^\(([ivxIVX]+)\)\s+(.+)$', 'roman_subsection'),
            ],
            
            # Page artifact patterns (headers/footers to ignore)
            'page_artifacts': [
                r'Page \d+ of \d+',
                r'.*Page.*of.*',
                r'Rev\.\s*\d+/\d+/\d+',
            ],
            
            # Continuation phrases for ALL CAPS lines
            'continuation_phrases': [
                'ERROR FREE', 'OR FREE FROM', 'WILL BE', 'SHALL BE',
                'IS MADE', 'ACCOUNT NO', 'BANK NAME', 'WITHOUT LIMITATION'
            ],
            
            # Known document headers
            'known_headers': [],
            
            # Generic words to skip as section titles
            'generic_words': ['THE', 'OR', 'AND', 'WITHOUT', 'WITH'],
            
            # Thresholds
            'max_header_length': 80,
            'short_line_threshold': 30,
            'y_tolerance': 3,
        }
        
        # Merge provided config with defaults
        self.config = default_config
        if config:
            self.config.update(config)
        
        # Extract config values
        self.content_patterns = self.config['content_patterns']
        self.section_patterns = self.config['section_patterns']
        self.page_artifacts = self.config['page_artifacts']
        self.continuation_phrases = self.config['continuation_phrases']
        self.known_headers = self.config['known_headers']
        self.generic_words = self.config['generic_words']
        self.max_header_length = self.config['max_header_length']
        self.short_line_threshold = self.config['short_line_threshold']
    
    def _update_progress(self, message: str, current: int, total: int):
        """Helper to update progress if callback is available"""
        if self.progress_callback:
            self.progress_callback(message, current, total)
    
    def load_all_text(self) -> List[Dict]:
        """Load all text with line and page tracking."""
        all_lines = []
        
        with pdfplumber.open(self.pdf_path) as pdf:
            num_pages = len(pdf.pages)
            pages_to_extract = min(num_pages, self.max_pages) if self.max_pages else num_pages
            
            # Initial message for large PDFs
            if pages_to_extract > 50:
                self._update_progress("This may take a few moments... Reading PDF pages", 0, pages_to_extract)
            
            for page_idx in range(pages_to_extract):
                # Update progress every 10 pages, for smaller PDFs, or for the last page
                if page_idx % 10 == 0 or pages_to_extract < 50 or page_idx == pages_to_extract - 1:
                    self._update_progress(
                        f"Reading page {page_idx + 1}/{pages_to_extract}", 
                        page_idx + 1, 
                        pages_to_extract
                    )
                
                page = pdf.pages[page_idx]
                text = page.extract_text()
                
                if text:
                    lines = text.split('\n')
                    for line_idx, line in enumerate(lines):
                        all_lines.append({
                            'text': line,
                            'page': page_idx + 1,
                            'line': line_idx + 1,
                            'global_idx': len(all_lines)
                        })
            
            # Ensure we show completion
            self._update_progress(f"Completed reading {pages_to_extract} pages", pages_to_extract, pages_to_extract)
        
        return all_lines
    
    def is_page_artifact(self, text: str) -> bool:
        """Check if text is a page header/footer artifact."""
        text = text.strip()
        
        # Check against configured artifact patterns
        for pattern in self.page_artifacts:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        return False
    
    def is_continuation_line(self, text: str) -> bool:
        """Check if a line is likely a continuation of previous content."""
        text = text.strip()
        
        # Check content patterns
        for pattern in self.content_patterns:
            if re.match(pattern, text):
                return True
        
        # All caps lines that are clearly continuations
        if text.isupper():
            # Check for continuation phrases
            for phrase in self.continuation_phrases:
                if phrase in text:
                    return True
        
        return False
    
    def parse_section(self, text: str) -> Optional[Dict]:
        """
        FIXED: Parse text to see if it's a section header with proper decimal handling.
        """
        text = text.strip()
        
        # Skip if it's a page artifact
        if self.is_page_artifact(text):
            return None
        
        # Skip if it's a continuation
        if self.is_continuation_line(text):
            return None
        
        # Check section patterns with improved precedence
        for pattern, section_type in self.section_patterns:
            match = re.match(pattern, text)
            if match:
                # FIXED: Handle decimal subsections properly
                if section_type == 'numbered_decimal_subsection':
                    return {
                        'type': 'decimal_subsection',
                        'parent_number': match.group(1),
                        'subsection_number': match.group(2),
                        'full_number': f"{match.group(1)}.{match.group(2)}",
                        'title': match.group(3).strip() if len(match.groups()) > 2 else '',
                        'content_start': match.group(3).strip() if len(match.groups()) > 2 else ''
                    }
                elif section_type == 'numbered_decimal_subsection_no_content':
                    return {
                        'type': 'decimal_subsection',
                        'parent_number': match.group(1),
                        'subsection_number': match.group(2),
                        'full_number': f"{match.group(1)}.{match.group(2)}",
                        'title': '',
                        'content_start': ''
                    }
                elif 'numbered_section' in section_type:
                    return {
                        'type': 'section',
                        'number': match.group(1),
                        'title': match.group(2).strip(),
                        'content_start': match.group(3).strip() if len(match.groups()) > 2 else ''
                    }
                else:
                    return {
                        'type': 'subsection',
                        'number': match.group(1),
                        'title': match.group(2).strip()
                    }
        
        # Check for unnumbered all-caps sections with colons
        if text.isupper() and ':' in text and len(text) < self.max_header_length:
            # Make sure it's not a continuation
            if not self.is_continuation_line(text):
                parts = text.split(':', 1)
                title = parts[0].strip()
                
                # Skip if title is too generic
                if title not in self.generic_words:
                    return {
                        'type': 'section',
                        'number': None,
                        'title': title,
                        'content_start': parts[1].strip() if len(parts) > 1 else ''
                    }
        
        return None
    
    def is_true_header(self, text: str, context: Dict) -> bool:
        """Determine if text is a true document header."""
        text = text.strip()
        
        # Skip empty or too long
        if not text or len(text) > self.max_header_length:
            return False
        
        # Skip page artifacts
        if self.is_page_artifact(text):
            return False
        
        # Skip obvious continuations
        if self.is_continuation_line(text):
            return False
        
        # Check if it's all caps and isolated
        if text.isupper():
            # Check exact matches against known headers
            if text in self.known_headers:
                return True
            
            # Check if it's isolated (empty lines around it)
            idx = context['global_idx']
            all_lines = context.get('all_lines', [])
            
            if idx > 0 and idx < len(all_lines) - 1:
                prev_empty = not all_lines[idx-1]['text'].strip()
                next_empty = not all_lines[idx+1]['text'].strip()
                
                # Headers are often isolated
                if prev_empty or next_empty:
                    # Additional checks to avoid false positives
                    if not any(text.endswith(p) for p in ['.', ',', ';']):
                        return True
        
        return False
    
    def should_join_lines(self, prev_text: str, curr_text: str, next_text: Optional[str] = None) -> bool:
        """Determine if current line should be joined with previous."""
        prev_text = prev_text.strip() if prev_text else ''
        curr_text = curr_text.strip() if curr_text else ''
        
        # Empty current = paragraph break
        if not curr_text:
            return False
        
        # Current is a section header = break
        if self.parse_section(curr_text):
            return False
        
        # Previous line characteristics
        prev_ends_sentence = bool(re.search(r'[.!?]["\'»]?\s*$', prev_text))
        prev_ends_colon = prev_text.endswith(':')
        prev_is_short = len(prev_text) < self.short_line_threshold
        
        # Special case: short lines ending with colon (like "Email:")
        if prev_is_short and prev_ends_colon:
            return False
        
        # If previous doesn't end with punctuation, usually continue
        if not prev_ends_sentence and not prev_ends_colon:
            return True
        
        # If current starts with lowercase, continue
        if curr_text and curr_text[0].islower():
            return True
        
        # Check for list patterns that should break
        if re.match(r'^\([a-z]\)|\([ivx]+\)|^[A-Z]\.|^\d+\.', curr_text):
            return False
        
        # If we know the next line
        if next_text is not None:
            next_text = next_text.strip()
            # If next is empty or section, and current ends sentence
            if (not next_text or self.parse_section(next_text)):
                if re.search(r'[.!?]["\'»]?\s*$', curr_text):
                    return False
        
        # Default: join if there's any ambiguity
        return True
    
    def extract_structured_content(self) -> Dict:
        """Extract content with proper structure and FIXED section handling."""
        # Update progress at start
        self._update_progress("Loading PDF content...", 0, 100)
        
        all_lines = self.load_all_text()
        
        self._update_progress("Analyzing document structure...", 50, 100)
        
        result = {
            'metadata': {
                'pdf_path': self.pdf_path,
                'pages_extracted': self.max_pages if self.max_pages else 'all',
                'config': {
                    'max_header_length': self.max_header_length,
                    'short_line_threshold': self.short_line_threshold,
                    'num_content_patterns': len(self.content_patterns),
                    'num_section_patterns': len(self.section_patterns),
                }
            },
            'headers': [],
            'sections': []
        }
        
        # First pass: identify true headers
        self._update_progress("Identifying headers...", 60, 100)
        for i, line_data in enumerate(all_lines):
            context = {
                'global_idx': i,
                'all_lines': all_lines
            }
            if self.is_true_header(line_data['text'], context):
                result['headers'].append({
                    'content': line_data['text'].strip(),
                    'page_number': line_data['page'],
                    'line_number': line_data['line']
                })
        
        # Second pass: build hierarchical structure
        self._update_progress("Building document structure...", 70, 100)
        current_section = None
        current_subsection = None
        paragraph_lines = []
        para_start_line = None
        para_start_page = None
        opening_paragraphs = []
        
        total_lines = len(all_lines)
        i = 0
        while i < total_lines:
            # Update progress periodically during structure building
            if i % 100 == 0 and i > 0:
                progress_pct = 70 + int((i / total_lines) * 25)  # 70-95%
                self._update_progress(f"Processing content ({i}/{total_lines} lines)...", progress_pct, 100)
            
            line_data = all_lines[i]
            text = line_data['text'].strip()
            
            # Skip page artifacts
            if self.is_page_artifact(text):
                i += 1
                continue
            
            # Skip if it's a header we already captured
            if any(h['content'] == text and h['page_number'] == line_data['page'] 
                  for h in result['headers']):
                i += 1
                continue
            
            # Empty line - might end paragraph
            if not text:
                if paragraph_lines:
                    # Save paragraph
                    para_content = ' '.join(paragraph_lines)
                    para_obj = {
                        'content': para_content,
                        'page_number': para_start_page,
                        'start_line': para_start_line,
                        'end_line': all_lines[i-1]['line'] if i > 0 else para_start_line
                    }
                    
                    # Add to appropriate location
                    if current_subsection:
                        if 'paragraphs' not in current_subsection:
                            current_subsection['paragraphs'] = []
                        current_subsection['paragraphs'].append(para_obj)
                    elif current_section:
                        if 'paragraphs' not in current_section:
                            current_section['paragraphs'] = []
                        current_section['paragraphs'].append(para_obj)
                    else:
                        opening_paragraphs.append(para_obj)
                    
                    paragraph_lines = []
                    para_start_line = None
                
                i += 1
                continue
            
            # Check if it's a section
            section_info = self.parse_section(text)
            if section_info:
                # Save any pending paragraph
                if paragraph_lines:
                    para_content = ' '.join(paragraph_lines)
                    para_obj = {
                        'content': para_content,
                        'page_number': para_start_page,
                        'start_line': para_start_line,
                        'end_line': all_lines[i-1]['line']
                    }
                    
                    if current_subsection:
                        if 'paragraphs' not in current_subsection:
                            current_subsection['paragraphs'] = []
                        current_subsection['paragraphs'].append(para_obj)
                    elif current_section:
                        if 'paragraphs' not in current_section:
                            current_section['paragraphs'] = []
                        current_section['paragraphs'].append(para_obj)
                    else:
                        opening_paragraphs.append(para_obj)
                    
                    paragraph_lines = []
                    para_start_line = None
                
                # FIXED: Handle decimal subsections properly
                if section_info['type'] == 'section':
                    current_section = {
                        'type': 'section',
                        'title': section_info['title'],
                        'page_number': line_data['page'],
                        'start_line': line_data['line'],
                        'end_line': line_data['line']
                    }
                    if section_info['number']:
                        current_section['number'] = section_info['number']
                    
                    result['sections'].append(current_section)
                    current_subsection = None
                    
                elif section_info['type'] == 'decimal_subsection':
                    # FIXED: Treat decimal subsections as regular sections with full number
                    current_section = {
                        'type': 'decimal_subsection',
                        'number': section_info['full_number'],  # Use "3.9" as the section number
                        'parent_number': section_info['parent_number'],
                        'subsection_number': section_info['subsection_number'],
                        'title': section_info['title'] or f"Section {section_info['full_number']}",
                        'page_number': line_data['page'],
                        'start_line': line_data['line'],
                        'end_line': line_data['line']
                    }
                    
                    result['sections'].append(current_section)
                    current_subsection = None
                    
                else:  # regular subsection
                    current_subsection = {
                        'type': 'subsection',
                        'number': section_info['number'],
                        'title': section_info['title'],
                        'page_number': line_data['page'],
                        'start_line': line_data['line'],
                        'end_line': line_data['line']
                    }
                    
                    if current_section:
                        if 'subsections' not in current_section:
                            current_section['subsections'] = []
                        current_section['subsections'].append(current_subsection)
                
                # Handle inline content
                if section_info.get('content_start'):
                    paragraph_lines = [section_info['content_start']]
                    para_start_line = line_data['line']
                    para_start_page = line_data['page']
                
                i += 1
                continue
            
            # Regular content line
            prev_text = paragraph_lines[-1] if paragraph_lines else (
                all_lines[i-1]['text'] if i > 0 else ''
            )
            next_text = all_lines[i+1]['text'] if i < len(all_lines) - 1 else None
            
            if paragraph_lines and not self.should_join_lines(prev_text, text, next_text):
                # End current paragraph
                para_content = ' '.join(paragraph_lines)
                para_obj = {
                    'content': para_content,
                    'page_number': para_start_page,
                    'start_line': para_start_line,
                    'end_line': all_lines[i-1]['line']
                }
                
                if current_subsection:
                    if 'paragraphs' not in current_subsection:
                        current_subsection['paragraphs'] = []
                    current_subsection['paragraphs'].append(para_obj)
                elif current_section:
                    if 'paragraphs' not in current_section:
                        current_section['paragraphs'] = []
                    current_section['paragraphs'].append(para_obj)
                else:
                    opening_paragraphs.append(para_obj)
                
                # Start new paragraph
                paragraph_lines = [text]
                para_start_line = line_data['line']
                para_start_page = line_data['page']
            else:
                # Continue paragraph
                if not paragraph_lines:
                    para_start_line = line_data['line']
                    para_start_page = line_data['page']
                paragraph_lines.append(text)
            
            i += 1
        
        # Save final paragraph
        if paragraph_lines:
            para_content = ' '.join(paragraph_lines)
            para_obj = {
                'content': para_content,
                'page_number': para_start_page,
                'start_line': para_start_line,
                'end_line': all_lines[-1]['line'] if all_lines else para_start_line
            }
            
            if current_subsection:
                if 'paragraphs' not in current_subsection:
                    current_subsection['paragraphs'] = []
                current_subsection['paragraphs'].append(para_obj)
            elif current_section:
                if 'paragraphs' not in current_section:
                    current_section['paragraphs'] = []
                current_section['paragraphs'].append(para_obj)
            else:
                opening_paragraphs.append(para_obj)
        
        # Add opening paragraphs if any
        if opening_paragraphs:
            result['opening_paragraphs'] = opening_paragraphs
        
        # Final progress update
        self._update_progress("Extraction complete", 100, 100)
        
        return result


def main():
    parser = argparse.ArgumentParser(description='Extract PDF with robust paragraph handling')
    parser.add_argument('pdf_path', help='Path to PDF file')
    parser.add_argument('--pages', type=int, help='Number of pages to extract')
    parser.add_argument('--output', help='Output JSON file')
    parser.add_argument('--indent', type=int, default=2, help='JSON indent')
    parser.add_argument('--config', default='pdf_reader_config.json', help='JSON config file for extraction patterns')
    
    args = parser.parse_args()
    
    # Load custom config if provided
    config = None
    if args.config:
        try:
            with open(args.config, 'r') as f:
                config = json.load(f)
        except FileNotFoundError:
            print(f"Config file {args.config} not found, using defaults")
    
    try:
        extractor = PDFParagraphExtractor(args.pdf_path, args.pages, config)
        result = extractor.extract_structured_content()
        
        json_str = json.dumps(result, indent=args.indent, ensure_ascii=False)
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(json_str)
            print(f"Saved to: {args.output}")
        else:
            print(json_str)
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()