from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import re
import html
import streamlit as st
from consts.category import CATEGORY_INFO, CATEGORY_KEYWORDS
from utils.pdf_extraction_utils import get_full_paragraph_content, get_full_paragraph_content_with_uuid
import copy
import uuid

from dataclasses import dataclass

@dataclass
class HighlightedBookmark:
    title: str
    para_info: dict




# Function to highlight matched text
def highlight_matched_text(content: str, match_info: Dict) -> str:
    """
    Highlight matched text in content for display.
    Returns HTML-formatted string with highlighting.
    """
    if not match_info:
        return html.escape(content)
    
    start = match_info['start_pos']
    end = match_info['end_pos']
    
    # Get the parts and escape HTML
    before = html.escape(content[:start])
    matched = html.escape(content[start:end])
    after = html.escape(content[end:])
    
    # Replace newlines with <br> for proper display
    before = before.replace('\n', '<br>')
    matched = matched.replace('\n', '<br>')
    after = after.replace('\n', '<br>')
    
    # Create highlighted version based on match type with more visible colors
    if match_info['type'] == 'keyword':
        # Bright red background with white text for exact keyword matches
        highlighted = f"{before}<span style='background-color: #ff4444; color: white; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{matched}</span>{after}"
    else:  # fuzzy
        # Bright orange background with dark text for fuzzy matches
        highlighted = f"{before}<span style='background-color: #ff9933; color: #000000; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{matched}</span>{after}"
    
    return highlighted

def organize_by_category(extracted_data: Dict, classifications: List[Dict]) -> Tuple[Dict, List[Dict]]:
    """Organize paragraphs by category and return both organized data and full classifications."""
    category_paragraphs = defaultdict(list)
    category_section_numbers = defaultdict(set)
    full_classifications = []
    
    for classification in classifications:
        category = classification['final_classification']['class']
        confidence = classification['final_classification']['confidence']
        
        full_content = get_full_paragraph_content_with_uuid(extracted_data, classification['UUID'])
        
        # Extract section number if present
        section = classification.get('section', '')
        section_number = None
        if section:
            # Extract number from section like "5. SECURITY DEPOSIT"
            match = re.match(r'^(\d+)\.\s+', section)
            if match:
                section_number = match.group(1)
                category_section_numbers[category].add(section_number)
        
        paragraph_info = {
            'id': classification['paragraph_id'],
            'UUID': classification.get('UUID', uuid.uuid4()),  # Ensure UUID is present
            'content': full_content,
            'confidence': confidence,
            'page': classification.get('page', 1),  # This should be the actual page from classification
            'lines': classification.get('lines', ''),
            'section': classification.get('section', ''),
            'section_number': section_number,
            'subsection': classification.get('subsection', ''),
            'all_classifications': classification.get('classifications', {}),  # IMPORTANT: Pass all classifications
            'final_classification': classification['final_classification']
        }
        
        # Only add to category_paragraphs if NOT unclassified (for bookmarking/highlighting)
        if category != 'UNCLASSIFIED':
            category_paragraphs[category].append(paragraph_info)
        
        # Store full classification data (including unclassified for analysis)
        full_classifications.append({
            'paragraph_id': classification['paragraph_id'],
            'UUID': classification.get('UUID', uuid.uuid4()),
            'content': full_content,  # Store full content, not truncated
            'content_preview': full_content[:200] + '...' if len(full_content) > 200 else full_content,
            'classifications': classification.get('classifications', {}),
            'final_classification': classification['final_classification'],
            'page': classification.get('page', 1),
            'section': classification.get('section', '')
        })
    
    # Sort by confidence
    for category in category_paragraphs:
        category_paragraphs[category].sort(key=lambda x: x['confidence'], reverse=True)
    
    # Add section numbers to category info
    final_categories = {}
    for category, paragraphs in category_paragraphs.items():
        # Find the most common section number for this category
        section_nums = [p['section_number'] for p in paragraphs if p['section_number']]
        if section_nums:
            # Use the most frequent section number
            most_common_num = max(set(section_nums), key=section_nums.count)
            final_categories[category] = {
                'paragraphs': paragraphs,
                'section_number': most_common_num
            }
        else:
            final_categories[category] = {
                'paragraphs': paragraphs,
                'section_number': None
            }
    
    return final_categories, full_classifications

# DO NOT PUT STYLES HERE - This is outside the function

def create_bookmarked_pdf_with_highlights(extracted_data: Dict, category_paragraphs: Dict, top_n: Optional[int] = None, original_pdf_bytes: bytes = None, highlightAndKeywords = False, shouldHighlightParas = True) -> Tuple[bytes, int, dict]:
    """Create a PDF with bookmarks and highlights using overlay approach."""
    import pdfplumber
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import Color
    from pypdf import PdfReader, PdfWriter
    import io
    import re
    # Define highlight color - Pale green (buff color as requested)
    pale_yellow_color = Color(255/255, 255/255, 204/255, alpha=0.4)  # Pale yellow with 40% opacity
    pale_green_color = Color(204/255, 255/255, 204/255, alpha=0.4)   # Pale green with 40% opacity  
    pale_blue_color = Color(204/255, 204/255, 255/255, alpha=0.4)    # Pale blue with 40% opacity   
    highlight_color = pale_green_color  # Use buff/pale green color

    category_paragraphs_updated = copy.deepcopy(category_paragraphs)

    # Filter out paragraphs with confidence < 85
    for category, data in category_paragraphs_updated.items():
        if isinstance(data, dict):
            paras = data['paragraphs']
        else:
            paras = data
        # keep only paragraphs with confidence > 85 for PDF marking
        filtered_paras = [para for para in paras if para.get('confidence', 0) > 0.85]
        # If no paragraphs with high confidence, keep all paragraphs
        if len(filtered_paras) == 0:
            filtered_paras = paras

        if isinstance(data, dict):
            data['paragraphs'] = filtered_paras
        else:
            category_paragraphs_updated[category] = filtered_paras
    
    category_paragraphs = category_paragraphs_updated
    
    # DEBUG: Check what we're receiving
    st.write("DEBUG: Checking page numbers in category_paragraphs")
    for cat, data in list(category_paragraphs.items())[:2]:  # Check first 2 categories
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        if paragraphs:
            st.write(f"Category: {cat}")
            for i, para in enumerate(paragraphs[:3]):  # First 3 paragraphs
                st.write(f"  Para {i+1}: ID={para['id']}, Page={para.get('page', 'MISSING')}, Section={para.get('section', 'N/A')}")
    
    # Create a mapping of paragraph IDs to their categories, keywords, and match info
    para_id_to_category = {}
    para_id_to_content = {}
    para_id_to_page = {}
    para_id_to_keywords = {}  # Store keywords to highlight
    
    for category, data in category_paragraphs.items():
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        for para in paragraphs:
            para_id = para['UUID']
            
            para_id_to_category[para_id] = {
                'category': category,
                'confidence': para['confidence'],
                'category_name': CATEGORY_INFO.get(category, {}).get('display_name', category),
                'method_used': para.get('final_classification', {}).get('method_used', 'unknown'),
                'section': para.get('section', ''),
                'subsection': para.get('subsection', '')
            }
            para_id_to_content[para_id] = para['content']
            para_id_to_page[para_id] = para.get('page', 1)
            
            # Extract keywords to highlight
            keywords_to_highlight = []
            
            # Get all classifications for this paragraph
            all_classifications = para.get('all_classifications', {})
            method_used = para.get('final_classification', {}).get('method_used', '')
            
            # Check for early termination methods with enhanced match info
            if all_classifications.get('early_termination', False):
                classification_method = all_classifications.get('classification_method', '')
                
                if classification_method == 'enhanced_keyword_priority' and 'enhanced_keyword_priority' in all_classifications:
                    match_info = all_classifications['enhanced_keyword_priority'].get('match_info', {})
                    if match_info and match_info.get('matched_text'):
                        keywords_to_highlight.append({
                            'text': match_info['matched_text'],
                            'type': 'keyword'
                        })
                        # Also add AND keywords if they were matched
                        if match_info.get('matched_and_keywords') and highlightAndKeywords:
                            for and_kw in match_info['matched_and_keywords']:
                                keywords_to_highlight.append({
                                    'text': and_kw,
                                    'type': 'and_keyword'
                                })
                elif classification_method == 'enhanced_fuzzy_priority' and 'enhanced_fuzzy_priority' in all_classifications:
                    match_info = all_classifications['enhanced_fuzzy_priority'].get('match_info', {})
                    if match_info and match_info.get('matched_text'):
                        keywords_to_highlight.append({
                            'text': match_info['matched_text'],
                            'type': 'fuzzy'
                        })
                        # Also add AND keywords if they were matched
                        if match_info.get('matched_and_keywords') and highlightAndKeywords:
                            for and_kw in match_info['matched_and_keywords']:
                                keywords_to_highlight.append({
                                    'text': and_kw,
                                    'type': 'and_keyword'
                                })
            
            # If no keywords found from match info, try to find from category keywords
            if not keywords_to_highlight and category in CATEGORY_KEYWORDS:
                content_lower = para['content'].lower()
                category_data = CATEGORY_KEYWORDS[category]
                
                # Check primary keywords
                for keyword in category_data.get('primary_keywords', []):
                    if keyword.lower() in content_lower:
                        keywords_to_highlight.append({
                            'text': keyword,
                            'type': 'keyword'
                        })
                        break
                
                # Check AND keywords
                for and_keyword in category_data.get('and_keywords', []):
                    if and_keyword.lower() in content_lower:
                        keywords_to_highlight.append({
                            'text': and_keyword,
                            'type': 'and_keyword'
                        })
            
            para_id_to_keywords[para_id] = keywords_to_highlight
    
    # Get all unique keywords to highlight across all categories
    all_keywords_to_highlight = set()
    for category, data in category_paragraphs.items():
        if category == 'UNCLASSIFIED':
            continue
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        num_to_consider = len(paragraphs) if top_n is None else min(top_n, len(paragraphs))
        for para in paragraphs[:num_to_consider]:
            if shouldHighlightParas:
                all_keywords_to_highlight.add(para['content'])
            else:
                keywords = para_id_to_keywords.get(para['UUID'], [])
                for kw in keywords:
                    all_keywords_to_highlight.add(kw['text'].lower())
    
    st.write(f"DEBUG: Keywords to highlight: {list(all_keywords_to_highlight)[:5]}...")  # Show first 5
    
    # Load original PDF
    original_pdf = PdfReader(io.BytesIO(original_pdf_bytes))
    final_writer = PdfWriter()
    
    if original_pdf.metadata:
        final_writer.add_metadata(original_pdf.metadata)
    
    st.write(f"DEBUG: PDF has {len(original_pdf.pages)} pages")
    
    # Extract text and find keyword locations
    keyword_locations = []  # List of (page_num, keyword_text, bbox)
    highlight_count = 0
    
    # Process each page to find ALL occurrences of keywords
    all_keywords_to_highlight_list = [(kw, 0) for kw in all_keywords_to_highlight]
    highlited_set = set()
    only_first_highlighted = set()
    with pdfplumber.open(io.BytesIO(original_pdf_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages):
            # Crop the page to remove margins on all sides (same as in extractor)
            page_width = float(page.width)
            page_height = float(page.height)
            
            # Crop 7% from top, 6% from bottom, 6% from left and right
            top_margin = page_height * 0.07    # 7% from top
            bottom_margin = page_height * 0.06 # 6% from bottom
            left_margin = page_width * 0.02    # 6% from left
            right_margin = page_width * 0.02   # 6% from right
            
            crop_box = (left_margin, top_margin, page_width - right_margin, page_height - bottom_margin)
            
            # Create cropped page
            cropped_page = page.within_bbox(crop_box)
            
            # Get all words on the cropped page
            words = cropped_page.extract_words(
                keep_blank_chars=False,
                use_text_flow=True,
            )
            
            if not words:
                continue
            
            # Search for each keyword on this page
            for i in range(len(all_keywords_to_highlight_list)):
                if i in highlited_set: continue
                (keyword_text, continuationNum) = all_keywords_to_highlight_list[i]
                if continuationNum>1: continue
                if not keyword_text:
                    continue
                # Determine the paragraph ID for this keyword occurrence
                isSamePageAsKeyword=False
                if continuationNum == 0:
                    for pid, content in para_id_to_content.items():
                        if keyword_text in content:
                            page = para_id_to_page[pid]
                            if page <= page_num + 2 and page >= page_num - 2:
                                # Found a keyword in this paragraph on the same page
                                isSamePageAsKeyword = True
                                break

                if continuationNum == 0 and not isSamePageAsKeyword:
                    continue


                # Normalize keyword for matching
                keyword_normalized = keyword_text.lower().strip()
                keyword_words_list = keyword_normalized.split()
                
                # For single-word keywords
                if len(keyword_words_list) == 1:
                    target_word = keyword_words_list[0]
                    for word in words:
                        word_text_normalized = word['text'].lower().strip()
                        # Check for exact match or match with punctuation
                        if (word_text_normalized == target_word or 
                            word_text_normalized.rstrip('.,;:!?') == target_word):
                            
                            # Found the keyword - create highlight box
                            bbox = (word['x0'] - 2, word['top'] - 2, 
                                   word['x1'] + 2, word['bottom'] + 2)
                            
                            keyword_locations.append((page_num, keyword_text, bbox))
                            highlight_count += 1
                            highlited_set.add(i)
                
                # For multi-word keywords
                elif len(keyword_words_list) > 20:
                    # For very long keywords, try to find the first 10 words first, then the last 10 words
                    first_10_words = keyword_words_list[:10]
                    last_10_words = keyword_words_list[-10:]

                    # Join and normalize
                    first_10_joined = ' '.join(first_10_words).lower()
                    last_10_joined = ' '.join(last_10_words).lower()

                    # Build a list of normalized word texts for easier searching
                    normalized_words = [w['text'].lower().strip() for w in words]
                    # Try to find the first 10 words sequence in the page
                    found_first = False
                    first_start_idx = None
                    for idx in range(len(normalized_words) - 10 + 1):
                        seq = normalized_words[idx:idx+10]
                        joined_seq = ' '.join(seq)
                        # Normalize sequences by removing whitespaces and special characters
                        normalized_seq = re.sub(r'[^a-zA-Z0-9]', '', joined_seq.replace(' ', '').lower())
                        normalized_first_10 = re.sub(r'[^a-zA-Z0-9]', '', first_10_joined.replace(' ', '').lower())
                        
                        if normalized_seq == normalized_first_10 or normalized_seq.__contains__(normalized_first_10) or normalized_first_10.__contains__(normalized_seq):
                            first_start_idx = idx
                            found_first = True
                            break

                    # Try to find the last 10 words sequence in the page
                    found_last = False
                    last_start_idx = None
                    for idx in range(len(normalized_words) - 10 + 1):
                        seq = normalized_words[idx:idx+10]
                        joined_seq = ' '.join(seq)
                        normalized_seq = re.sub(r'[^a-zA-Z0-9]', '', joined_seq.replace(' ', '').lower())
                        normalized_last_10 = re.sub(r'[^a-zA-Z0-9]', '', last_10_joined.replace(' ', '').lower())
                        if normalized_seq == normalized_last_10 or normalized_seq.__contains__(normalized_last_10) or normalized_last_10.__contains__(normalized_seq):
                            last_start_idx = idx
                            found_last = True
                            break

                    if found_first and found_last and last_start_idx >= first_start_idx:
                        # The match is from first_start_idx to last_start_idx+10
                        last_end_idx = last_start_idx + 10
                        last_end_idx = min(last_end_idx, len(words) - 1)
                        while words[first_start_idx]['top']>words[last_end_idx]['bottom']:
                            last_end_idx -= 1

                        matched_words = words[first_start_idx:last_end_idx]
                        
                        x0 = min(w['x0'] for w in matched_words) - 2
                        y0 = min(w['top'] for w in matched_words) - 2
                        x1 = max(w['x1'] for w in matched_words) + 2
                        y1 = max(w['bottom'] for w in matched_words) + 2
                        bbox = (x0, y0, x1, y1)
                        keyword_locations.append((page_num, keyword_text, bbox))
                        highlight_count += 1
                        highlited_set.add(i)
                    elif found_first and not found_last:
                        # Try to match as many consecutive words as possible after the first 10
                        match_length = 0
                        idx = first_start_idx + match_length
                        # Remove special characters and numbers from normalized words and keyword_words_list
                        normalized_words_cleaned = [re.sub(r'[^a-zA-Z\s]', '', w) for w in normalized_words]
                        keyword_words_list_cleaned = [re.sub(r'[^a-zA-Z\s]', '', kw) for kw in keyword_words_list]

                        complete_word_str = ''.join(normalized_words_cleaned[idx:])
                        word_to_find_str = ""

                        while match_length < len(keyword_words_list_cleaned) and complete_word_str.__contains__(word_to_find_str):
                            word_to_find_str+=keyword_words_list_cleaned[match_length]
                            match_length+=1
                            idx+=1

                        base_word_top = words[first_start_idx]['top']
                        #Filter matched words 
                        
                        match_length = min(match_length, len(words) - first_start_idx - 1)
                        while base_word_top>words[first_start_idx + match_length]['bottom']:
                            match_length -= 1

                        matched_words = words[first_start_idx:first_start_idx + match_length]
                        org_match_length = match_length

                        if matched_words:
                            x0 = min(w['x0'] for w in matched_words) - 2
                            y0 = min(w['top'] for w in matched_words) - 2
                            x1 = max(w['x1'] for w in matched_words) + 2
                            y1 = max(w['bottom'] for w in matched_words) + 2
                            bbox = (x0, y0, x1, y1)
                            keyword_locations.append((page_num, keyword_text, bbox))
                            highlight_count += 1
                            highlited_set.add(i)
                            if len(keyword_words_list)-match_length>10 and org_match_length >=9:
                                missing_words_original = keyword_words_list[match_length+2:]
                                missing_string_original = ' '.join(missing_words_original)
                                all_keywords_to_highlight_list.append((missing_string_original, continuationNum+1))
                    elif found_last and not found_first:
                        # Fallback: Start searching for the word from the end 
                        match_length = 0
                        idx = last_start_idx + 9  # End of the last 10 words
                        # Remove special characters and numbers from normalized words and keyword_words_list
                        normalized_words_cleaned = [re.sub(r'[^a-zA-Z\s]', '', w) for w in normalized_words]
                        keyword_words_list_cleaned = [re.sub(r'[^a-zA-Z\s]', '', kw) for kw in keyword_words_list]

                        complete_word_str = ''.join(normalized_words_cleaned[:idx+1])  # Up to and including idx
                        word_to_find_str = ""

                        # Build backwards
                        while match_length < len(keyword_words_list_cleaned) and complete_word_str.__contains__(word_to_find_str) and idx>=0:
                            word_to_find_str = keyword_words_list_cleaned[-(match_length+1)] + word_to_find_str
                            match_length += 1
                            idx -= 1

                        # Now, matched_words are from (last_start_idx + 10 - match_length) to (last_start_idx + 10)
                        start_idx = last_start_idx + 10 - match_length
                        end_idx = last_start_idx + 10

                        if end_idx-start_idx>10:
                            base_word_top = words[start_idx]['top']
                            end_word_bottom = words[end_idx - 1]['bottom']
                            # Increment start_idx until the starting word is above the ending word
                            while start_idx < end_idx - 1 and base_word_top > end_word_bottom:
                                start_idx += 1
                                base_word_top = words[start_idx]['top']
                            matched_words = words[start_idx:end_idx]

                        #ensure starting word is on top of the ending word


                        matched_words = words[start_idx:end_idx]
                        org_match_length = match_length

                        if matched_words:
                            x0 = min(w['x0'] for w in matched_words) - 2
                            y0 = min(w['top'] for w in matched_words) - 2
                            x1 = max(w['x1'] for w in matched_words) + 2
                            y1 = max(w['bottom'] for w in matched_words) + 2
                            bbox = (x0, y0, x1, y1)
                            keyword_locations.append((page_num, keyword_text, bbox))
                            highlight_count += 1
                            highlited_set.add(i)

                    else:
                        # Fallback if it's a continuation word
                        # if continuationNum > 0:






                        pass
                else:
                    # Build lines of words
                    # Instead of matching only within lines, try to match the entire keyword phrase
                    # across all words on the page, using a robust comparison that ignores punctuation and numbers.

                    # Build a list of normalized word texts for easier searching
                    normalized_words = [w['text'].lower().strip() for w in words]
                    keyword_words_list_normalized = [kw.lower().strip() for kw in keyword_words_list]

                    # Remove special characters and numbers for more robust matching
                    normalized_words_cleaned = [re.sub(r'[^a-zA-Z\s]', '', w) for w in normalized_words]
                    keyword_words_list_cleaned = [re.sub(r'[^a-zA-Z\s]', '', kw) for kw in keyword_words_list_normalized]

                    # Join the cleaned words for the keyword and for the page
                    keyword_joined_cleaned = ''.join(keyword_words_list_cleaned).strip()
                    # Try to find the full keyword sequence in the page using a sliding window
                    found_full = False
                    full_start_idx = None
                    match_length = len(keyword_words_list_cleaned)
                    for idx in range(len(normalized_words_cleaned) - match_length + 10 - 1):
                        seq = normalized_words_cleaned[idx:idx + match_length+10]
                        joined_seq = ''.join(seq).strip()
                        # Use the same logic as in the "first 10 words" case
                        if (
                            joined_seq == keyword_joined_cleaned or
                            joined_seq.__contains__(keyword_joined_cleaned) 
                        ):
                            end = idx + match_length+10
                            found_full = True
                            while(
                                end>idx and (
                                    joined_seq == keyword_joined_cleaned or
                                    joined_seq.__contains__(keyword_joined_cleaned)
                                )
                            ):
                                full_start_idx = idx
                                idx+=1
                                seq = normalized_words_cleaned[idx:end]
                                joined_seq = ''.join(seq).strip()
                                
                                
                                
                            break

                    if found_full:
                        matched_words = words[full_start_idx:full_start_idx + match_length]
                        x0 = min(w['x0'] for w in matched_words) - 2
                        y0 = min(w['top'] for w in matched_words) - 2
                        x1 = max(w['x1'] for w in matched_words) + 2
                        y1 = max(w['bottom'] for w in matched_words) + 2
                        bbox = (x0, y0, x1, y1)
                        keyword_locations.append((page_num, keyword_text, bbox))
                        highlight_count += 1
                        highlited_set.add(i)
                    else:
                        # Fallback: try the old line-based approach as a backup
                        lines = []
                        current_line = []
                        last_y = None

                        for word in sorted(words, key=lambda w: (w['top'], w['x0'])):
                            if last_y is None or abs(word['top'] - last_y) < 5:  # Same line threshold
                                current_line.append(word)
                            else:
                                if current_line:
                                    lines.append(current_line)
                                current_line = [word]
                            last_y = word['top']

                        if current_line:
                            lines.append(current_line)

                        # Search for multi-word keyword in lines
                        for line in lines:
                            for start_idx in range(len(line) - len(keyword_words_list) + 1):
                                word_sequence = line[start_idx:start_idx + len(keyword_words_list)]
                                sequence_text = ' '.join([w['text'] for w in word_sequence])
                                sequence_normalized = sequence_text.lower().strip()
                                sequence_clean = ' '.join([w['text'].rstrip('.,;:!?') for w in word_sequence])
                                sequence_clean_normalized = sequence_clean.lower().strip()
                                if (sequence_normalized == keyword_normalized or
                                    sequence_clean_normalized == keyword_normalized or
                                    re.sub(r'\s+', ' ', sequence_normalized) == keyword_normalized):
                                    x0 = min(w['x0'] for w in word_sequence) - 2
                                    y0 = min(w['top'] for w in word_sequence) - 2
                                    x1 = max(w['x1'] for w in word_sequence) + 2
                                    y1 = max(w['bottom'] for w in word_sequence) + 2
                                    bbox = (x0, y0, x1, y1)
                                    keyword_locations.append((page_num, keyword_text, bbox))
                                    highlight_count += 1
                                    highlited_set.add(i)
    
    st.write(f"DEBUG: Found {highlight_count} keyword occurrences to highlight")
    
    # Create overlay PDFs for each page with keyword highlights
    overlay_pdfs = {}
    
    for page_num in range(len(original_pdf.pages)):
        page = original_pdf.pages[page_num]
        page_width = float(page.mediabox.width)
        page_height = float(page.mediabox.height)
        
        # Create overlay for this page
        overlay_buffer = io.BytesIO()
        overlay_canvas = canvas.Canvas(overlay_buffer, pagesize=(page_width, page_height))
        
        # Check if we have any highlights for this page
        highlights_on_page = False
        
        for loc_page_num, keyword_text, bbox in keyword_locations:
            if loc_page_num == page_num:
                x0, y0, x1, y1 = bbox
                
                # Convert coordinates (pdfplumber uses top-left origin, reportlab uses bottom-left)
                y0_converted = page_height - y1
                y1_converted = page_height - y0
                
                # Determine the category for this keyword occurrence
                category = None
                for para_id, content in para_id_to_content.items():
                    if content.lower().__contains__(keyword_text.lower()):
                        category = para_id_to_category[para_id]['category']
                        break
                if category and 'color' in CATEGORY_INFO[category]:
                    overlay_canvas.setFillColor(CATEGORY_INFO[category]['color'])
                else:
                    overlay_canvas.setFillColor(highlight_color)  # fallback
                
                # Draw highlight rectangle
                overlay_canvas.rect(x0, y0_converted, x1 - x0, y1_converted - y0_converted, 
                                  fill=1, stroke=0)
                highlights_on_page = True
        
        # Save overlay
        overlay_canvas.save()
        overlay_buffer.seek(0)
        
        if highlights_on_page:
            overlay_pdfs[page_num] = PdfReader(overlay_buffer)
    
    # Merge original pages with overlays
    for page_num, page in enumerate(original_pdf.pages):
        # Add overlay if exists
        if page_num in overlay_pdfs:
            overlay_page = overlay_pdfs[page_num].pages[0]
            page.merge_page(overlay_page)
        
        final_writer.add_page(page)
    
    # ADD COMPREHENSIVE BOOKMARKS
    
    # First, add a main table of contents bookmark
    toc_bookmark = final_writer.add_outline_item("Categories", 0)
    
    # Create bookmarks organized by category
    category_bookmarks = {}
    
    # Sort categories by importance and section number
    sorted_categories = []
    for cat, data in category_paragraphs.items():
        if cat == 'UNCLASSIFIED':  # Skip unclassified in bookmarks
            continue
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        section_number = data.get('section_number') if isinstance(data, dict) else None
        sorted_categories.append((cat, paragraphs, section_number))
    
    sorted_categories.sort(key=lambda x: (
        int(x[2]) if x[2] else 999,  # Sort by section number first
        CATEGORY_INFO.get(x[0], {}).get('order', 999)  # Then by predefined order
    ))
    
    st.write(f"DEBUG: Creating bookmarks for {len(sorted_categories)} categories")
    
    # Add bookmarks for each category
    highlited_bookmakrs = defaultdict(list)
    for cat_idx, (category, paragraphs, section_number) in enumerate(sorted_categories):
        if not paragraphs:
            continue
        
        display_name = CATEGORY_INFO.get(category, {}).get('display_name', category)
        
        # Find first occurrence page for this category
        first_page_num = None
        
        if paragraphs:
            first_para = paragraphs[0]
            para_id = first_para['UUID']
            
            # Get the page number from the paragraph data
            page_from_para = first_para.get('page', 1)
            
            # DEBUG
            st.write(f"DEBUG: Category '{display_name}' first para {first_para['id']}, page field value: {page_from_para}")
            
            first_page_num = page_from_para - 1  # Convert to 0-based
            
            # Ensure valid page number
            first_page_num = max(0, min(first_page_num, len(original_pdf.pages) - 1))
            
            st.write(f"DEBUG: Setting category bookmark to page {first_page_num + 1} (0-based: {first_page_num})")
        
        if first_page_num is not None:
            # Add category bookmark under TOC
            num_to_show = len(paragraphs) if top_n is None else min(top_n, len(paragraphs))
            bookmark_title = f"{display_name}({num_to_show})"
            category_bookmark = final_writer.add_outline_item(
                bookmark_title, 
                first_page_num,
                parent=toc_bookmark
            )
            category_bookmarks[category] = category_bookmark
            
            # Add sub-bookmarks for each paragraph (up to top N or ALL if top_n is None)
            for i in range(num_to_show):
                para = paragraphs[i]
                para_id = para['UUID']
                para_sec_id = para.get('id', '')
                
                # Get page number for this specific paragraph
                para_page = para.get('page', 1)
                para_page_num = para_page - 1  # Convert to 0-based
                para_page_num = max(0, min(para_page_num, len(original_pdf.pages) - 1))
                
                # DEBUG for first few
                if i < 2:
                    st.write(f"  DEBUG: Sub-bookmark {i+1} para {para_sec_id}, page: {para_page} -> 0-based: {para_page_num}")
                
                # Get keywords for bookmark title
                keywords_found = para_id_to_keywords.get(para_id, [])
                
                method_used = para.get('final_classification', {}).get('method_used', 'unknown')
                section_info = para.get('section', '')
                if para.get('subsection'):
                    section_info += f" - {para['subsection']}"
                                
                # Add paragraph bookmark under category
                bookmark_name = category + f"_{i+1}_" + para_sec_id
                final_writer.add_outline_item(
                    bookmark_name, 
                    para_page_num,
                    parent=category_bookmark
                )
                bkmrk = HighlightedBookmark(title=bookmark_name, para_info=para)
                
                highlited_bookmakrs[category].append(bkmrk)
    
    # Save final PDF with bookmarks and highlights
    output_buffer = io.BytesIO()
    final_writer.write(output_buffer)
    output_buffer.seek(0)
    
    st.write(f"DEBUG: Finished creating PDF with {highlight_count} highlights and bookmarks")
    
    return output_buffer.read(), highlight_count, highlited_bookmakrs

