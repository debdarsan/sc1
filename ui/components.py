import streamlit as st
import base64
from typing import Dict, List
import plotly.graph_objects as go
from consts.ui import *
from consts.category import *
import uuid
import re
from contract_classifiers.mixins import EnhancedTelecomContractClassifier
from utils.pdf_extraction_utils import *
from utils.pdf_manipulation_utils import *
import pandas as pd
import html
from session_states import ss
import json
import os

def get_download_basename(original_filename: str) -> str:
    """Extracts the base name from a filename based on the pattern '{ContractID}_[ContractName]OriginalDocName.pdf'."""
    # First, look for a part in brackets like [ContractName]
    match = re.search(r'\[.*\]', original_filename)
    if match:
        # If found, the desired part is everything after it
        doc_name_with_ext = original_filename[match.end():]
        base_name, _ = os.path.splitext(doc_name_with_ext)
        # Strip leading characters that might be separators
        return base_name.lstrip(' _-')

    # If no bracketed part, look for an underscore separator for {ContractID}_
    parts = original_filename.split('_')
    if len(parts) > 1:
        # Assume the last part is the original document name
        doc_name_with_ext = parts[-1]
        base_name, _ = os.path.splitext(doc_name_with_ext)
        return base_name

    # If no patterns match, use the original filename without extension
    base_name, _ = os.path.splitext(original_filename)
    return base_name

def display_pdf(pdf_bytes: bytes, show_viewer: bool = True):
    """Display PDF in Streamlit with various options."""
    if show_viewer:
        st.subheader("📄 PDF Viewer")
        
        # Check file size
        size_mb = len(pdf_bytes) / (1024 * 1024)
        
        # For large files or if inline display fails, provide download-first approach
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.info(f"PDF Size: {size_mb:.1f} MB | {len(pdf_bytes):,} bytes")
        
        with col2:
            original_filename = ss.get('original_filename', 'contract.pdf')
            base_name = get_download_basename(original_filename)
            download_filename = f"{base_name}_bkmrk.pdf"
            st.download_button(
                label="📥 Download PDF",
                data=pdf_bytes,
                file_name=download_filename,
                mime="application/pdf",
                key="pdf_viewer_download_main"
            )
        
        # Try to display inline only for smaller PDFs
        if size_mb < 2:  # Only try inline display for PDFs under 2MB
            try:
                base64_pdf = base64.b64encode(pdf_bytes).decode('utf-8')

                with open("test.txt", "w", encoding='utf-8') as f:
                    f.write(base64_pdf)
                
                # Use object tag with proper fallback
                pdf_display = f'''
                <div style="border: 2px solid #ddd; border-radius: 5px; padding: 10px; background-color: #f9f9f9;">
                    <object data="data:application/pdf;base64,{base64_pdf}" 
                            type="application/pdf" 
                            width="100%" 
                            height="800px"
                            style="border: none;">
                        <p style="text-align: center; padding: 20px;">
                            <strong>PDF Preview not available in your browser.</strong><br>
                            Please download the PDF using the button above to view it.
                        </p>
                    </object>
                </div>
                '''
                st.markdown(pdf_display, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Could not display PDF inline: {str(e)}")
                st.info("Please download the PDF to view it.")
        else:
            st.warning(f"PDF is too large ({size_mb:.1f} MB) for inline viewing. Please download it to view.")
            
            # Show summary info instead
            st.success("✅ PDF processing complete!")
            st.write("**Features added to your PDF:**")
            st.write("- 📑 Bookmarks organized by legal category")
            st.write("- 🌾 Buff-colored highlights on classified paragraphs")
            st.write("- 📊 Confidence scores for each classification")
            st.write("- 📋 Original document structure preserved")

def create_classification_chart(classifications_data: Dict, selected_methods: List[str]) -> go.Figure:
    """Create a radar chart showing classification scores from selected methods."""
    # Handle the new cascading structure
    if classifications_data.get('early_termination', False):
        # Early termination case
        method_used = classifications_data.get('classification_method', 'unknown')
        if method_used in ['enhanced_keyword_priority', 'enhanced_fuzzy_priority']:
            method_data = classifications_data.get(method_used, {})
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=[method_data.get('confidence', 0)],
                theta=[method_used.replace('_', ' ').title()],
                fill='toself',
                name='Confidence',
                hovertemplate=f'%{{theta}}<br>Confidence: %{{r:.1%}}<br>Class: {method_data.get("class", "N/A")}',
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=False,
                height=400,
                title=f"Classification via {method_used.replace('_', ' ').title()}"
            )
            
            return fig
    
    # Filter to only selected methods and exclude control keys
    filtered_data = {k: v for k, v in classifications_data.items() 
                    if k in selected_methods and k not in ['classification_method', 'early_termination']}
    
    if not filtered_data:
        # Empty chart
        fig = go.Figure()
        fig.update_layout(
            title="No classification data available",
            height=400
        )
        return fig
    
    method_labels = [METHOD_NAMES.get(m, m) for m in filtered_data.keys()]
    
    # Get scores for each method
    scores = []
    classes = []
    
    for method in filtered_data.keys():
        if method in filtered_data:
            scores.append(filtered_data[method]['confidence'])
            classes.append(CATEGORY_INFO.get(filtered_data[method]['class'], {}).get('display_name', 
                                            filtered_data[method]['class']))
        else:
            scores.append(0)
            classes.append('N/A')
    
    # Create radar chart
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=scores,
        theta=method_labels,
        fill='toself',
        name='Confidence',
        hovertemplate='%{theta}<br>Confidence: %{r:.1%}<br>Class: %{text}',
        text=classes
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        height=400,
        title="Classification Confidence by Selected Methods"
    )
    
    return fig

def display_highest_scoring_paragraph(classifications: List[Dict], classifier: EnhancedTelecomContractClassifier):
    """Display the highest scoring paragraph with detailed breakdown."""
    
    highest_scoring = classifier.find_highest_scoring_paragraph(classifications)
    
    if highest_scoring:
        st.markdown("---")
        st.subheader("🏆 Highest Scoring Paragraph (90% + 1% per AND Keyword)")
        
        # Create columns for the display
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.markdown(f"**Paragraph ID:** {highest_scoring['paragraph_id']}")
            st.markdown(f"**Category:** {highest_scoring['category']}")
            st.markdown(f"**Method:** {highest_scoring['method'].replace('_', ' ').title()}")
            if highest_scoring.get('section'):
                st.markdown(f"**Section:** {highest_scoring['section']}")
            st.markdown(f"**Page:** {highest_scoring['page']}")
        
        with col2:
            # Large confidence display
            confidence_pct = highest_scoring['confidence'] * 100
            st.metric(
                label="Final Score", 
                value=f"{confidence_pct:.0f}%",
                help="90% base + 1% per AND keyword"
            )
        
        # Scoring breakdown
        match_details = highest_scoring.get('match_details', {})
        if match_details:
            st.markdown("**📊 Scoring Breakdown:**")
            
            base_score = match_details.get('base_score', 0.90)
            and_matches = match_details.get('and_matches', 0)
            and_bonus = match_details.get('and_bonus', 0)
            matched_and_keywords = match_details.get('matched_and_keywords', [])
            
            # Create a visual breakdown
            breakdown_col1, breakdown_col2, breakdown_col3 = st.columns(3)
            
            with breakdown_col1:
                st.info(f"**Base Score**\n{base_score:.0%}")
            
            with breakdown_col2:
                if and_matches > 0:
                    st.success(f"**AND Bonus**\n+{and_bonus:.0%} ({and_matches} keywords)")
                else:
                    st.warning("**AND Bonus**\n+0% (no AND keywords)")
            
            with breakdown_col3:
                final_score = highest_scoring['confidence']
                st.metric("**Final Score**", f"{final_score:.0%}")
            
            # Show matched keywords
            if matched_and_keywords:
                st.markdown(f"**🎯 AND Keywords Found:** {', '.join(matched_and_keywords)}")
            
            # Show primary keyword match
            primary_keyword = match_details.get('matched_text', '')
            if primary_keyword:
                st.markdown(f"**🔑 Primary Keyword:** \"{primary_keyword}\"")
        
        # Content preview with highlighting
        st.markdown("**📝 Content Preview:**")
        content_preview = highest_scoring['content_preview']
        
        # Try to highlight the keywords if match details are available
        if match_details:
            primary_keyword = match_details.get('matched_text', '')
            matched_and_keywords = match_details.get('matched_and_keywords', [])
            
            highlighted_content = html.escape(content_preview)
            
            # Highlight primary keyword in red
            if primary_keyword:
                highlighted_content = re.sub(
                    re.escape(primary_keyword),
                    f"<span style='background-color: #ff4444; color: white; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{primary_keyword}</span>",
                    highlighted_content,
                    flags=re.IGNORECASE
                )
            
            # Highlight AND keywords in green
            for and_kw in matched_and_keywords:
                highlighted_content = re.sub(
                    re.escape(and_kw),
                    f"<span style='background-color: #00aa00; color: white; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{and_kw}</span>",
                    highlighted_content,
                    flags=re.IGNORECASE
                )
            
            # Replace newlines with <br> for proper display
            highlighted_content = highlighted_content.replace('\n', '<br>')
            
            st.markdown(f"""
            <div style='background-color: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #dee2e6; margin-top: 10px; line-height: 1.6;'>
                {highlighted_content}
            </div>
            """, unsafe_allow_html=True)
        else:
            txt_area_key = "highest_scoring_content" + uuid.uuid4().hex
            st.text_area("Content", content_preview, height=100, disabled=True, key=txt_area_key)
    
    else:
        st.info("No enhanced keyword matches found in this document.")

def display_enhanced_scoring_stats(classifications: List[Dict]):
    """Display enhanced scoring statistics."""
    
    # Count different scoring ranges
    scoring_ranges = {
        "90%": 0,      # Base score only
        "91%": 0,      # Base + 1 AND keyword
        "92%": 0,      # Base + 2 AND keywords
        "93%": 0,      # Base + 3 AND keywords
        "94%+": 0      # Base + 4+ AND keywords
    }
    
    enhanced_method_count = 0
    total_and_keywords_found = 0
    max_score = 0
    
    for cls in classifications:
        final_class = cls.get('final_classification', {})
        method_used = final_class.get('method_used', '')
        confidence = final_class.get('confidence', 0)
        
        if method_used in ['enhanced_keyword_priority', 'enhanced_fuzzy_priority']:
            enhanced_method_count += 1
            max_score = max(max_score, confidence)
            
            # Get match details to count AND keywords
            classifications_data = cls.get('classifications', {})
            method_key = method_used.replace('_priority', '')
            match_info = classifications_data.get(method_key, {}).get('match_info', {})
            and_matches = match_info.get('and_matches', 0)
            total_and_keywords_found += and_matches
            
            # Categorize by score
            confidence_pct = int(confidence * 100)
            if confidence_pct == 90:
                scoring_ranges["90%"] += 1
            elif confidence_pct == 91:
                scoring_ranges["91%"] += 1
            elif confidence_pct == 92:
                scoring_ranges["92%"] += 1
            elif confidence_pct == 93:
                scoring_ranges["93%"] += 1
            else:
                scoring_ranges["94%+"] += 1
    
    if enhanced_method_count > 0:
        st.markdown("### 🎯 Enhanced Scoring Statistics (90% + 1% per AND Keyword)")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Enhanced Matches", enhanced_method_count)
        
        with col2:
            avg_and_keywords = total_and_keywords_found / enhanced_method_count if enhanced_method_count > 0 else 0
            st.metric("Avg AND Keywords", f"{avg_and_keywords:.1f}")
        
        with col3:
            st.metric("Highest Score", f"{max_score:.0%}")
        
        # Score distribution
        st.markdown("**Score Distribution:**")
        score_df = pd.DataFrame([
            {"Score Range": score, "Count": count, "Meaning": meaning} 
            for (score, count), meaning in zip(scoring_ranges.items(), [
                "Primary keyword only",
                "Primary + 1 AND keyword", 
                "Primary + 2 AND keywords",
                "Primary + 3 AND keywords",
                "Primary + 4+ AND keywords"
            ]) if count > 0
        ])
        
        if not score_df.empty:
            st.dataframe(score_df, hide_index=True, use_container_width=True)
        
        # Explanation
        st.info("""
        **Scoring System:**
        - 90% = Primary keyword match only
        - 91% = Primary keyword + 1 AND keyword  
        - 92% = Primary keyword + 2 AND keywords
        - 93% = Primary keyword + 3 AND keywords
        - 94%+ = Primary keyword + 4+ AND keywords (max 99%)
        """)
    else:
        st.warning("No enhanced keyword matches found in this document.")


def show_result_pdf_controls():
    """Display controls for the processed PDF and classification results."""
    st.markdown("---")

    st.subheader("📎 PDF Controls")
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        # Download button
        original_filename = ss.get('original_filename', 'contract.pdf')
        base_name = get_download_basename(original_filename)
        download_filename = f"{base_name}_bkmrk.pdf"

        st.download_button(
            label="📥 Download PDF",
            data=ss['processed_pdf'],
            file_name=download_filename,
            mime="application/pdf",
            use_container_width=True
        )

    with col2:
        # Download CSV button
        st.download_button(
            label="📥 Download Bookmarks CSV",
            data=ss['csv_bytes'],
            file_name="bookmarks.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col3:
        # Toggle PDF viewer
        if st.button("👁️ Toggle Viewer" if ss.show_pdf else "👁️ Show Viewer", 
                    use_container_width=True):
            ss.show_pdf = not ss.show_pdf
    
    with col4:
        # Clear PDF button
        if st.button("🗑️ Clear PDF", use_container_width=True):
            for key in ['processed_pdf', 'category_paragraphs', 'highlight_count', 
                        'full_classifications', 'extracted_data', 'method_stats', 'classifier_instance']:
                if key in ss:
                    del ss[key]
            st.rerun()
    
    with col5:
        # Export classifications
        if st.button("📊 Export Data", use_container_width=True):
            export_data = {
                'categories': {},
                'classifications': ss['full_classifications'],
                'method_statistics': ss.get('method_stats', {}),
                'enhanced_features': {
                    'scoring_system': '90% base + 1% per AND keyword',
                    'highlighting': 'ALL' if ss.get('top_n') is None else ss.get('top_n'),
                    'and_condition_bonuses': True,
                    'confidence_thresholds': {
                        'enhanced_keyword': '90-99%',
                        'enhanced_fuzzy': '85-94%',
                        'fallback_methods': '75%+'
                    }
                }
            }
            
            for cat, data in ss['category_paragraphs'].items():
                export_data['categories'][cat] = {
                    'section_number': data.get('section_number'),
                    'paragraph_count': len(data['paragraphs']),
                    'avg_confidence': sum(p['confidence'] for p in data['paragraphs']) / len(data['paragraphs'])
                }
            
            st.download_button(
                label="💾 Download JSON",
                data=json.dumps(export_data, indent=2),
                file_name="enhanced_classification_data.json",
                mime="application/json"
            )
    with col6:
        st.download_button(
        label="📦 Download ZIP (PDF+CSV)",
        data=ss["zip_buffer"],
        file_name="bundle.zip",
        mime="application/zip",
        use_container_width=True
    )
    
    st.markdown("---")

def render_enhanced_summary_tab(ss):
    # Enhanced summary section
    if ss.category_paragraphs is None or not ss.category_paragraphs:
        st.info("📋 Please process a PDF to see the enhanced classification summary.")
    else:
        st.subheader("📊 Enhanced Classification Summary (90% + 1% AND Keyword Scoring)")
            
            # Display enhanced scoring statistics FIRST
        if 'full_classifications' in ss and ss['full_classifications']:
            display_enhanced_scoring_stats(ss['full_classifications'])
            
            # Display highest scoring paragraph
        if 'full_classifications' in ss and 'classifier_instance' in ss and ss['classifier_instance'] and ss['full_classifications']:
            display_highest_scoring_paragraph(
                    ss['full_classifications'], 
                    ss['classifier_instance']
                )
            
            # Count unclassified paragraphs for separate display
        total_paragraphs = len(ss['full_classifications'])
        classified_paragraphs = sum(len(data['paragraphs']) if isinstance(data, dict) else len(data) 
                                        for data in ss['category_paragraphs'].values())
        unclassified_count = total_paragraphs - classified_paragraphs
            
            # Show enhanced method statistics
        if 'method_stats' in ss and ss['method_stats']:
            st.markdown("---")
            st.markdown("### 📈 Method Performance Overview")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("🎯+ Enhanced Keywords", ss['method_stats']['enhanced_keyword_priority'])
            with col2:
                st.metric("🔍+ Enhanced Fuzzy", ss['method_stats']['enhanced_fuzzy_priority'])
            with col3:
                st.metric("🤖 Fallback Methods", ss['method_stats']['fallback_methods'])
            with col4:
                st.metric("📄 Total Paragraphs", total_paragraphs)
            
            # Show classification overview
        col1, col2 = st.columns(2)
        with col1:
            st.metric("✅ Classified Paragraphs", classified_paragraphs, 
                            f"{(classified_paragraphs/total_paragraphs*100):.1f}% of total")
        with col2:
            if unclassified_count > 0:
                st.metric("❓ Unclassified Paragraphs", unclassified_count, 
                                f"{(unclassified_count/total_paragraphs*100):.1f}% of total")
            else:
                st.metric("❓ Unclassified Paragraphs", 0, "Perfect classification!")
            
        if unclassified_count > 0:
            st.info(f"💡 Note: {unclassified_count} unclassified paragraphs are excluded from bookmarks and highlights but available in detailed analysis.")
            
            # Enhanced summary information
        highlighting_mode = "ALL classified paragraphs" if ss.top_n is None else f"Top {ss.top_n} per category"
        st.success(f"🌾 **Highlighting Mode**: {highlighting_mode} highlighted in buff color")
            
            # Create enhanced summary dataframe (only for classified categories)
        st.markdown("### 📋 Categories Found")
        summary_data = []
        for category, data in ss.category_paragraphs.items():
            if category == 'UNCLASSIFIED':  # Skip unclassified in main summary
                continue
                    
            paragraphs = data['paragraphs'] if isinstance(data, dict) else data
            section_number = data.get('section_number') if isinstance(data, dict) else None
                
            info = CATEGORY_INFO.get(category, {'display_name': category, 'emoji': '📄'})
            avg_conf = sum(p['confidence'] for p in paragraphs) / len(paragraphs) if paragraphs else 0
                
            display_text = f"{info['emoji']} {info['display_name']}"
                
                # Show which sections contain this category
            section_nums = sorted(set(p['section_number'] for p in paragraphs if p['section_number']))
            if section_nums:
                sections_text = f"Sections: {', '.join(section_nums)}"
            else:
                sections_text = "Various sections"
                
                # Count enhanced matches
            enhanced_matches = sum(1 for p in paragraphs 
                                        if p.get('final_classification', {}).get('method_used', '').startswith('enhanced_'))
                
            summary_data.append({
                    'Category': display_text,
                    'Paragraphs': len(paragraphs),
                    'Enhanced Matches': f"{enhanced_matches}/{len(paragraphs)}",
                    'Avg Confidence': f"{avg_conf:.1%}",
                    'Found In': sections_text
                })
            
            # Sort by primary section number
        df = pd.DataFrame(summary_data)
        if not df.empty:
            st.dataframe(df, hide_index=True, use_container_width=True)
            
            # Enhanced highlight info
        if 'highlight_count' in ss and ss['highlight_count'] is not None:
            total_highlighted = sum(len(data['paragraphs']) for data in ss['category_paragraphs'].values())
            st.info(f"🌾 {total_highlighted} paragraphs highlighted in buff color (ALL classified paragraphs)")
            
            # Enhanced methods info
        st.info(f"📊 Enhanced cascading: Keyword+ (90%+1%) → Fuzzy+ (85%+1%) → {len(ss.selected_methods)} fallback methods\n"
                    f"⚠️ Weighted average threshold: > 75% required | 🎯+ 90% base + 1% per AND keyword bonuses")


def construct_para_filtering_options(ss, filter_option):
    all_classifications = ss['full_classifications']
            
        # Apply filter
    if filter_option == "Classified Only":
        filtered_classifications = [cls for cls in all_classifications 
                                        if cls['final_classification']['class'] != 'UNCLASSIFIED']
    elif filter_option == "Unclassified Only":
        filtered_classifications = [cls for cls in all_classifications 
                                        if cls['final_classification']['class'] == 'UNCLASSIFIED']
    else:  # "All"
        filtered_classifications = all_classifications
        
        # Show count
    st.info(f"Showing {len(filtered_classifications)} of {len(all_classifications)} paragraphs")
        
        # Select paragraph to analyze
    para_options = []
    para_map = {}
        
    for idx, cls in enumerate(filtered_classifications):
            # Find original index in full classifications
        original_idx = all_classifications.index(cls)
            
        method_used = cls['final_classification'].get('method_used', 'unknown')
        method_badge = ""
        if method_used == 'enhanced_keyword_priority':
            method_badge = " 🎯+"
        elif method_used == 'enhanced_fuzzy_priority':
            method_badge = " 🔍+"
        elif method_used == 'keyword_priority':
            method_badge = " 🎯"
        elif method_used == 'fuzzy_priority':
            method_badge = " 🔍"
        elif method_used == 'fallback_methods':
            method_badge = " 🤖"
            
        # preview = cls.get('content_preview', cls['content'][:200] + '...' if len(cls['content']) > 200 else cls['content'])
        label = f"{cls['paragraph_id']} - {cls['final_classification']['class']} ({cls['final_classification']['confidence']:.1%}){method_badge}"
        if cls['section']:
            label += f" - {cls['section']}"
        para_options.append(label)
        para_map[label] = original_idx

    return para_options, para_map

def render_detailed_classification_tab(ss):
    st.subheader("🔍 Enhanced Detailed Classification Analysis")
            
        # Filter for classified/unclassified paragraphs
    if 'extracted_data' in ss and ss['extracted_data']:
            # Add filter selection
        col1, col2 = st.columns([1, 3])
        with col1:
            filter_option = st.selectbox(
                    "Show paragraphs:",
                    options=["All", "Classified Only", "Unclassified Only"],
                    help="Filter paragraphs by classification status"
                )
            
        with st.expander("📄 View Complete Extracted Text from PDF", expanded=False):
            full_text = get_all_text_from_extracted_data(ss['extracted_data'])
                
                # Show text with download option
            st.text_area("Full PDF Text", full_text, height=400)
                
                # Download button for full text
            st.download_button(
                    label="📥 Download Full Text",
                    data=full_text,
                    file_name="extracted_text.txt",
                    mime="text/plain"
                )
        
        # Check if classifications exist
    if 'full_classifications' not in ss or not ss['full_classifications']:
        st.info("📋 Please process a PDF first to see detailed classification scores.")
        st.markdown("""
            **How to use this enhanced feature:**
            1. Upload a PDF contract
            2. Click 'Process Contract' 
            3. Return to this tab to analyze individual paragraph classifications with 90% + 1% AND keyword details
            """)
    else:
            # Filter classifications based on selection
          # Map to original index
        para_options, para_map = construct_para_filtering_options(ss, filter_option)
            
        if not para_options:
            st.warning(f"No paragraphs found for filter: {filter_option}")
        else:
            selected_para_label = st.selectbox("Select a paragraph to view enhanced detailed scores:", para_options)
                
            if selected_para_label:
                selected_idx = para_map[selected_para_label]
                selected_cls = ss['full_classifications'][selected_idx]
                    
                    # Show paragraph info
                st.markdown(f"**Paragraph ID:** {selected_cls['paragraph_id']}")
                st.markdown(f"**Page:** {selected_cls['page']}")
                if selected_cls['section']:
                    st.markdown(f"**Section:** {selected_cls['section']}")
                    
                    # Show winner with enhanced details
                winner = selected_cls['final_classification']
                winner_display = CATEGORY_INFO.get(winner['class'], {}).get('display_name', winner['class'])
                method_used = winner.get('method_used', 'unknown')
                    
                if method_used == 'enhanced_keyword_priority':
                    method_label = "🎯+ Enhanced Keyword Match (90% + 1% per AND)"
                    agreement_desc = "High confidence enhanced keyword match with AND condition bonuses"
                elif method_used == 'enhanced_fuzzy_priority':
                    method_label = "🔍+ Enhanced Fuzzy Match (85% + 1% per AND)"
                    agreement_desc = "High confidence enhanced fuzzy match with relevance scoring and AND bonuses"
                elif method_used == 'keyword_priority':
                    method_label = "🎯 Keyword Match"
                    agreement_desc = "High confidence keyword match"
                elif method_used == 'fuzzy_priority':
                    method_label = "🔍 Fuzzy Match"
                    agreement_desc = "High confidence fuzzy match"
                elif method_used == 'below_threshold':
                    method_label = "⚠️ Below Threshold"
                    agreement_desc = "All methods scored below 65% confidence"
                elif method_used == 'below_weighted_threshold':
                    method_label = "⚠️ Below 75% Threshold"
                    agreement_desc = "Weighted average below required 75% threshold"
                else:
                    method_label = "🤖 Fallback Methods"
                    agreement_desc = f"Agreement: {winner.get('agreement_level', 'unknown')}"
                    
                if winner['class'] == 'UNCLASSIFIED' and method_used == 'below_threshold':
                    st.warning(f"⚠️ **UNCLASSIFIED** - All methods scored below 65% threshold (max: {winner['confidence']:.1%})")
                elif winner['class'] == 'UNCLASSIFIED' and method_used == 'below_weighted_threshold':
                    original_class = winner.get('original_classification', 'Unknown')
                    st.warning(f"⚠️ **UNCLASSIFIED** - {original_class} detected but weighted average below 75% threshold ({winner['confidence']:.1%})")
                else:
                    st.success(f"🏆 **Winner:** {winner_display} (Confidence: {winner['confidence']:.1%}) - {method_label}")
                    
                st.info(f"**Classification Method:** {agreement_desc}")
                    
                    # Enhanced content display with keyword highlighting
                with st.expander("📝 **Paragraph Content** (with Enhanced Keyword Highlighting)", expanded=True):
                        # Get enhanced match info if available
                    match_info = None
                        
                        # Check if early termination with enhanced match info
                    if selected_cls['classifications'].get('early_termination', False):
                        method_key = selected_cls['classifications'].get('classification_method')
                        if method_key in selected_cls['classifications']:
                            match_info = selected_cls['classifications'][method_key].get('match_info')
                        
                        # Display content with enhanced highlighting
                    full_text = selected_cls['content']
                        
                    if match_info:
                            # Show enhanced match details with color legend
                        if match_info['type'] == 'keyword':
                            st.markdown("""
                                <div style='margin-bottom: 10px;'>
                                    <span style='background-color: #ff4444; color: white; padding: 2px 6px; border-radius: 3px;'>Red = Primary keyword match (90%)</span>
                                    <span style='background-color: #00aa00; color: white; padding: 2px 6px; border-radius: 3px; margin-left: 10px;'>Green = AND keyword bonus (+1% each)</span>
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Show enhanced match details
                            primary_keyword = match_info['matched_text']
                            base_score = match_info.get('base_score', 0.90)
                            and_bonus = match_info.get('and_bonus', 0)
                            final_score = match_info.get('final_score', 0.90)
                            and_matches = match_info.get('and_matches', 0)
                            matched_and_keywords = match_info.get('matched_and_keywords', [])
                                
                            st.markdown(f"**🎯+ Enhanced keyword match:** <span style='background-color: #ff4444; color: white; font-weight: bold; padding: 2px 6px; border-radius: 3px;'>{primary_keyword}</span>", unsafe_allow_html=True)
                            st.markdown(f"**Base score:** {base_score:.0%} → **Enhanced score:** {final_score:.0%}")
                            if and_matches > 0:
                                st.markdown(f"**AND conditions met ({and_matches}):** {', '.join(matched_and_keywords)}")
                                st.markdown(f"**AND bonus:** +{and_bonus:.0%} ({and_matches} × 1%)")
                                
                        else:  # fuzzy
                            st.markdown("""
                                <div style='margin-bottom: 10px;'>
                                    <span style='background-color: #ff9933; color: #000000; padding: 2px 6px; border-radius: 3px;'>Orange = Primary fuzzy match (85%)</span>
                                    <span style='background-color: #00aa00; color: white; padding: 2px 6px; border-radius: 3px; margin-left: 10px;'>Green = AND keyword bonus (+1% each)</span>
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Show enhanced fuzzy match details
                            target_keyword = match_info['target_keyword']
                            matched_text = match_info['matched_text']
                            similarity = match_info['similarity']
                            enhanced_score = match_info.get('enhanced_score', 0.85)
                            and_matches = match_info.get('and_matches', 0)
                            matched_and_keywords = match_info.get('matched_and_keywords', [])
                                
                            st.markdown(f"**🔍+ Enhanced fuzzy match:** Looking for <span style='background-color: #e0e0e0; color: #000000; padding: 2px 4px; border-radius: 3px; font-family: monospace;'>{target_keyword}</span>, found <span style='background-color: #ff9933; color: #000000; font-weight: bold; padding: 2px 6px; border-radius: 3px;'>{matched_text}</span>", unsafe_allow_html=True)
                            st.markdown(f"**Similarity:** {similarity:.1%} → **Enhanced score:** {enhanced_score:.0%}")
                            if and_matches > 0:
                                st.markdown(f"**AND conditions met ({and_matches}):** {', '.join(matched_and_keywords)}")
                                st.markdown(f"**AND bonus:** +{and_matches}% ({and_matches} × 1%)")
                            
                            # Create enhanced highlighted version
                        highlighted_html = highlight_matched_text(full_text, match_info)
                            
                            # Also highlight AND keywords if present
                        if match_info.get('matched_and_keywords'):
                            for and_kw in match_info['matched_and_keywords']:
                                    # Find and highlight AND keywords in green
                                and_kw_lower = and_kw.lower()
                                if and_kw_lower in full_text.lower():
                                        # Simple replacement for AND keywords
                                    highlighted_html = re.sub(
                                            re.escape(and_kw),
                                            f"<span style='background-color: #00aa00; color: white; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{and_kw}</span>",
                                            highlighted_html,
                                            flags=re.IGNORECASE
                                        )
                            
                            # Display with HTML in a styled container
                        st.markdown(f"""
                            <div style='background-color: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #dee2e6; margin-top: 10px; line-height: 1.6; color: #212529;'>
                            {highlighted_html}
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                            # No enhanced match info available (fallback methods or unclassified)
                        if winner['class'] != 'UNCLASSIFIED':
                            st.info("💡 Classification based on advanced ML/pattern analysis (no single keyword match)")
                            
                            # Still check for any keywords that might be present
                        content_lower = full_text.lower()
                        found_keywords = []
                        found_and_keywords = []
                            
                        if winner['class'] in CATEGORY_KEYWORDS:
                            category_data = CATEGORY_KEYWORDS[winner['class']]
                                
                                # Check primary keywords
                            for kw in category_data.get('primary_keywords', []):
                                if kw.lower() in content_lower:
                                    found_keywords.append(kw)
                                
                                # Check AND keywords
                            for and_kw in category_data.get('and_keywords', []):
                                if and_kw.lower() in content_lower:
                                    found_and_keywords.append(and_kw)
                            
                        if found_keywords or found_and_keywords:
                            st.markdown("**Found relevant keywords (not primary classification trigger):**")
                                # Show color legend
                            st.markdown("""
                                <div style='margin-bottom: 10px;'>
                                    <span style='background-color: #ffff00; color: #000000; padding: 2px 6px; border-radius: 3px; box-shadow: 0 0 3px rgba(0,0,0,0.3);'>Yellow = Primary keywords found</span>
                                    <span style='background-color: #90ee90; color: #000000; padding: 2px 6px; border-radius: 3px; margin-left: 10px;'>Light Green = AND keywords found</span>
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Highlight all found keywords
                            highlighted_text = html.escape(full_text)
                                
                                # Highlight primary keywords in yellow
                            for kw in found_keywords:
                                escaped_kw = re.escape(kw)
                                pattern = re.compile(escaped_kw, re.IGNORECASE)
                                highlighted_text = pattern.sub(
                                        lambda m: f"<span style='background-color: #ffff00; color: #000000; font-weight: bold; padding: 2px 4px; border-radius: 3px; box-shadow: 0 0 3px rgba(0,0,0,0.3);'>{html.escape(m.group(0))}</span>", 
                                        highlighted_text
                                    )
                                
                                # Highlight AND keywords in light green
                            for and_kw in found_and_keywords:
                                escaped_and_kw = re.escape(and_kw)
                                pattern = re.compile(escaped_and_kw, re.IGNORECASE)
                                highlighted_text = pattern.sub(
                                        lambda m: f"<span style='background-color: #90ee90; color: #000000; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{html.escape(m.group(0))}</span>", 
                                        highlighted_text
                                    )
                                
                                # Replace newlines with <br> for proper display
                            highlighted_text = highlighted_text.replace('\n', '<br>')
                                
                            st.markdown(f"""
                                <div style='background-color: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #dee2e6; margin-top: 10px; line-height: 1.6; color: #212529;'>
                                {highlighted_text}
                                </div>
                                """, unsafe_allow_html=True)
                                
                            if found_keywords and found_and_keywords:
                                st.caption(f"Found {len(found_keywords)} primary keywords and {len(found_and_keywords)} AND keywords")
                            elif found_keywords:
                                st.caption(f"Found {len(found_keywords)} primary keywords")
                            elif found_and_keywords:
                                st.caption(f"Found {len(found_and_keywords)} AND keywords")
                        else:
                                # Show plain text in a styled container
                            escaped_text = html.escape(full_text).replace('\n', '<br>')
                            st.markdown(f"""
                                <div style='background-color: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #dee2e6; margin-top: 10px; line-height: 1.6; color: #212529;'>
                                {escaped_text}
                                </div>
                                """, unsafe_allow_html=True)
                    
                    # Enhanced classification justification
                with st.expander("🎯+ Enhanced Classification Justification (90% + 1% Scoring)", expanded=True):
                        # Get the full paragraph text for analysis
                    full_text = selected_cls['content']
                    full_text_lower = full_text.lower()
                        
                    st.markdown("### Why This Enhanced Classification?")
                        
                    if method_used == 'enhanced_keyword_priority':
                        st.success("🎯+ **Enhanced Keyword Match Found (90% + 1% per AND keyword)**")
                            
                            # Extract the enhanced match details from the reasoning
                        if 'reasoning' in winner:
                            reasoning_parts = winner['reasoning'].split(' | ')
                            primary_match = reasoning_parts[0] if reasoning_parts else winner['reasoning']
                                
                            st.markdown(f"**Primary Match:** {primary_match}")
                                
                                # Show AND condition details if present
                            if len(reasoning_parts) > 1:
                                for part in reasoning_parts[1:]:
                                    if "AND keywords" in part:
                                        st.markdown(f"**✅ {part}**")
                                    elif "AND bonus" in part:
                                        st.markdown(f"**➕ {part}**")
                                    elif "Final score" in part:
                                        st.markdown(f"**🎯 {part}**")
                            
                            # Get enhanced match info from classifications
                        if (selected_cls['classifications'].get('early_termination', False) and 
                                'enhanced_keyword_priority' in selected_cls['classifications']):
                            match_info = selected_cls['classifications']['enhanced_keyword_priority'].get('match_info', {})
                            if match_info:
                                st.markdown("**📊 Detailed Scoring Breakdown:**")
                                st.markdown(f"- Base confidence: **90%** (primary keyword match)")
                                st.markdown(f"- AND keywords found: **{match_info.get('and_matches', 0)}**")
                                if match_info.get('matched_and_keywords'):
                                    st.markdown(f"- AND keywords: {', '.join(match_info['matched_and_keywords'])}")
                                and_bonus = match_info.get('and_bonus', 0)
                                st.markdown(f"- AND bonus: **+{and_bonus:.0%}** ({match_info.get('and_matches', 0)} × 1%)")
                                st.markdown(f"- **Final score: {match_info.get('final_score', 0.90):.0%}**")
                                    
                                st.markdown(f"**🏷️ Classification:** {CATEGORY_INFO.get(winner['class'], {}).get('display_name', winner['class'])}")
                        
                    elif method_used == 'enhanced_fuzzy_priority':
                        st.warning("🔍+ **Enhanced Fuzzy Pattern Match Found (85% + 1% per AND keyword)**")
                            
                            # Extract enhanced fuzzy match details from the reasoning
                        if 'reasoning' in winner:
                            reasoning_parts = winner['reasoning'].split(' | ')
                            primary_match = reasoning_parts[0] if reasoning_parts else winner['reasoning']
                                
                            st.markdown(f"**Primary Match:** {primary_match}")
                                
                                # Show AND condition details if present
                            if len(reasoning_parts) > 1:
                                for part in reasoning_parts[1:]:
                                    if "AND keywords" in part:
                                        st.markdown(f"**✅ {part}**")
                                    elif "AND bonus" in part:
                                        st.markdown(f"**➕ {part}**")
                            
                            # Get enhanced fuzzy match info
                        if (selected_cls['classifications'].get('early_termination', False) and 
                                'enhanced_fuzzy_priority' in selected_cls['classifications']):
                            match_info = selected_cls['classifications']['enhanced_fuzzy_priority'].get('match_info', {})
                            if match_info:
                                st.markdown("**📊 Enhanced Fuzzy Scoring Details:**")
                                st.markdown(f"- Target keyword: `{match_info.get('target_keyword', 'N/A')}`")
                                st.markdown(f"- Matched text: `{match_info.get('matched_text', 'N/A')}`")
                                st.markdown(f"- Similarity score: {match_info.get('similarity', 0):.1%}")
                                st.markdown(f"- Base confidence: **85%** (fuzzy match)")
                                st.markdown(f"- AND keywords found: **{match_info.get('and_matches', 0)}**")
                                if match_info.get('matched_and_keywords'):
                                    st.markdown(f"- AND keywords: {', '.join(match_info['matched_and_keywords'])}")
                                and_bonus = match_info.get('and_matches', 0) * 0.01
                                st.markdown(f"- AND bonus: **+{and_bonus:.0%}** ({match_info.get('and_matches', 0)} × 1%)")
                                st.markdown(f"- **Enhanced score: {match_info.get('enhanced_score', 0.85):.0%}**")
                                    
                                st.markdown(f"**🏷️ Classification:** {CATEGORY_INFO.get(winner['class'], {}).get('display_name', winner['class'])}")
                        
                    elif method_used == 'below_threshold':
                        st.error("⚠️ **All Methods Scored Below 65% Threshold**")
                        st.markdown("This paragraph was automatically marked as UNCLASSIFIED because no classification method achieved the minimum 65% confidence threshold.")
                        st.markdown("**This typically indicates:**")
                        st.markdown("- Generic contract language without specific legal category markers")
                        st.markdown("- Content that doesn't fit into any predefined category")
                        st.markdown("- Ambiguous text that classifiers couldn't confidently categorize")
                        
                    elif method_used == 'below_weighted_threshold':
                        st.warning("⚠️ **Below 75% Weighted Average Threshold**")
                            
                            # Get the original classification if available
                        original_class = winner.get('original_classification', 'Unknown')
                        st.markdown(f"This paragraph was initially classified as **{original_class}** but was reclassified as UNCLASSIFIED because:")
                        st.markdown(f"- **Weighted average confidence**: {winner['confidence']:.1%}")
                        st.markdown(f"- **Required threshold**: 75%")
                        st.markdown("")
                        st.info("💡 **Why 75% threshold?**\n\n"
                                    "To ensure high accuracy and prevent misclassifications, all categories require "
                                    "at least 75% weighted average confidence from the fallback classification methods. "
                                    "This helps maintain the reliability of contract analysis.\n\n"
                                    "Note: Enhanced keyword matching (90%+) and enhanced fuzzy matching (85%+) bypass this threshold "
                                    "as they are high-confidence priority methods with AND condition bonuses.")
                            
                            # Show what evidence was found (if any)
                        if 'reasoning' in winner and winner['reasoning']:
                            st.markdown("**Classification reasoning:**")
                            st.code(winner['reasoning'])
                        
                    else:  # fallback_methods
                        st.info("🤖 **Multiple AI/ML Methods Used**")
                            
                            # Show detailed voting breakdown
                        st.markdown("### Method-by-Method Analysis")
                            
                            # Method weights for voting
                        method_weights = {
                                'llama': 2.0,  # Higher weight for LLaMA
                                'llm': 1.5,    # Higher weight for LLM
                                'legal_bert': 1.3,
                                'embedding': 1.2,
                                'ontology': 1.1,
                                'regex': 0.9,
                                'ner': 1.0,
                                'dep_parsing': 1.0,
                                'rst': 1.0
                            }
                            
                            # Create a detailed breakdown of how each method voted
                        method_details = []
                        if selected_cls['classifications'] and not selected_cls['classifications'].get('early_termination', False):
                            for method, result in selected_cls['classifications'].items():
                                if method not in ['classification_method', 'early_termination', 'keyword_fuzzy']:
                                    method_name = METHOD_NAMES.get(method, method)
                                    category = result['class']
                                    category_display = CATEGORY_INFO.get(category, {}).get('display_name', category)
                                    confidence = result['confidence']
                                        
                                    method_details.append({
                                            'Method': method_name,
                                            'Category': category_display,
                                            'Confidence': confidence,
                                            'Weighted Score': confidence * method_weights.get(method, 1.0)
                                        })
                            
                        if method_details:
                                # Sort by weighted score
                            method_details.sort(key=lambda x: x['Weighted Score'], reverse=True)
                                
                                # Show as dataframe
                            details_df = pd.DataFrame(method_details)
                            st.dataframe(details_df, hide_index=True)
                                
                                # Explain the winner
                            st.markdown("### Why This Category Won")
                                
                            winner_category = winner['class']
                            winner_display = CATEGORY_INFO.get(winner_category, {}).get('display_name', winner_category)
                                
                                # Count how many methods voted for the winner
                            winner_votes = sum(1 for m in method_details if m['Category'] == winner_display)
                            total_methods = len(method_details)
                                
                            st.markdown(f"**Winning Category:** {winner_display}")
                            st.markdown(f"**Methods that agreed:** {winner_votes}/{total_methods} ({winner_votes/total_methods*100:.0f}%)")
                            st.markdown(f"**Final Confidence:** {winner['confidence']:.1%}")
                            st.markdown(f"**Agreement Level:** {winner.get('agreement_level', 'N/A')}")
                                
                                # Show which methods disagreed and what they thought
                            disagreeing_methods = [m for m in method_details if m['Category'] != winner_display]
                            if disagreeing_methods:
                                st.markdown("**Methods that disagreed:**")
                                for method in disagreeing_methods[:3]:  # Show top 3 disagreements
                                    st.write(f"- {method['Method']} thought it was {method['Category']} ({method['Confidence']:.1%} confidence)")
                        
                        # Show enhanced category definition with AND keywords
                    st.markdown("### Enhanced Category Definition (90% + 1% AND Keywords)")
                    winner_category = winner['class']
                        
                    if winner_category in CATEGORY_KEYWORDS:
                        category_data = CATEGORY_KEYWORDS[winner_category]
                        display_name = CATEGORY_INFO.get(winner_category, {}).get('display_name', winner_category)
                            
                        st.markdown(f"**{display_name} includes:**")
                            
                            # Show enhanced category description
                        category_descriptions = {
                                'LATENCY_WAIVER': 'Exemptions or waivers for delays, response time violations, or latency threshold breaches',
                                'FORCE_MAJEURE_WAIVER': 'Waivers or exclusions related to force majeure events, acts of God, or unforeseen circumstances',
                                'OFFNET_DEPLOYMENT_SLA_PENALTIES': 'Penalties for delays or violations in off-network service deployments',
                                'ONNET_DEPLOYMENT_SLA_PENALTIES': 'Penalties for delays or violations in on-network service deployments',
                                'DEPLOYMENT_SLA_PENALTIES': 'General penalties for deployment, installation, or provisioning delays',
                                'PERFORMANCE_PENALTIES': 'Penalties for performance issues, KPI violations, or quality benchmarks',
                                'UNCLASSIFIED': 'General contract language that doesn\'t fit specific penalty or waiver categories'
                            }
                            
                        if winner_category in category_descriptions:
                            st.info(category_descriptions[winner_category])
                            
                            # Show primary and AND keywords
                        st.markdown("**Primary keywords to look for (90% base score):**")
                        primary_keywords = category_data.get('primary_keywords', [])
                        found_primary = [kw for kw in primary_keywords if kw.lower() in full_text_lower]
                            
                        if found_primary:
                            st.success("**Found in this paragraph:**")
                            for kw in found_primary[:5]:
                                st.write(f"✓ {kw}")
                            if len(found_primary) > 5:
                                st.write(f"✓ ... and {len(found_primary) - 5} more")
                        else:
                            st.warning("**Note:** No exact primary keywords found")
                            
                            # Show AND keywords
                        st.markdown("**AND keywords (+1% each, only checked if primary found):**")
                        and_keywords = category_data.get('and_keywords', [])
                        found_and = [kw for kw in and_keywords if kw.lower() in full_text_lower]
                            
                        if found_and:
                            st.success("**AND keywords found:**")
                            for kw in found_and:
                                st.write(f"✓ {kw} (+1% bonus)")
                        else:
                            st.info("**AND keywords not found:**")
                            for kw in and_keywords[:3]:
                                st.write(f"✗ {kw}")
                            
                            # Show total possible score
                        max_possible_score = 90 + min(len(and_keywords), 9)  # Cap at 99%
                        st.markdown(f"**Maximum possible score for this category:** {max_possible_score}% (90% base + up to {min(len(and_keywords), 9)}% AND bonus)")
                        
                    st.markdown("**💡 Scoring Summary:**")
                    st.info("""
                        - **90%** = Primary keyword match only
                        - **91%** = Primary keyword + 1 AND keyword
                        - **92%** = Primary keyword + 2 AND keywords  
                        - **93%** = Primary keyword + 3 AND keywords
                        - **94%+** = Primary keyword + 4+ AND keywords (max 99%)
                        - AND keywords only searched when primary keyword is found
                        """)
                    
                    # Create two columns for scores
                col1, col2 = st.columns(2)
                    
                with col1:
                        # Enhanced classification scores table
                    st.markdown("### Enhanced Method Results")
                        
                        # Handle the new enhanced cascading structure
                    if selected_cls['classifications'].get('early_termination', False):
                            # Early termination case
                        method_used_key = selected_cls['classifications'].get('classification_method', 'unknown')
                        if method_used_key in selected_cls['classifications']:
                            result = selected_cls['classifications'][method_used_key]
                            method_name = method_used_key.replace('_', ' ').title()
                            class_name = CATEGORY_INFO.get(result['class'], {}).get('display_name', result['class'])
                                
                                # Show enhanced details
                            note = result.get('reasoning', 'Enhanced high priority match')
                            if 'enhanced' in method_used_key:
                                note += " (with 90% + 1% AND keyword scoring)"
                                
                            scores_data = [{
                                    'Method': f"{method_name} (Priority)",
                                    'Classification': class_name,
                                    'Confidence': f"{result['confidence']:.1%}",
                                    'Note': note
                                }]
                                
                            st.info("🚀 Early termination: Enhanced classification stopped after high-confidence match found.")
                    else:
                            # Fallback methods case
                        scores_data = []
                        for method, result in selected_cls['classifications'].items():
                            if method in ['classification_method', 'early_termination', 'keyword_fuzzy']:
                                continue
                                
                            method_name = METHOD_NAMES.get(method, method)
                            class_name = CATEGORY_INFO.get(result['class'], {}).get('display_name', result['class'])
                                
                                # Check if LLaMA and add reasoning if available
                            if method == 'llama' and 'reasoning' in result and result['reasoning']:
                                reasoning_preview = result['reasoning'][:50] + "..." if len(result['reasoning']) > 50 else result['reasoning']
                                raw_conf = result.get('raw_confidence', result['confidence'])
                                scores_data.append({
                                        'Method': f"{method_name} 🦙",
                                        'Classification': class_name,
                                        'Confidence': f"{result['confidence']:.1%}",
                                        'Note': f"{reasoning_preview} (raw: {raw_conf})"
                                    })
                            else:
                                scores_data.append({
                                        'Method': method_name,
                                        'Classification': class_name,
                                        'Confidence': f"{result['confidence']:.1%}",
                                        'Note': ''
                                    })
                            
                    if scores_data:
                        scores_df = pd.DataFrame(scores_data)
                        st.dataframe(scores_df, hide_index=True, use_container_width=True)
                        
                        # Show full LLaMA reasoning if available
                    if (not selected_cls['classifications'].get('early_termination', False) and 
                            'llama' in selected_cls['classifications'] and 
                            selected_cls['classifications']['llama'].get('reasoning')):
                        with st.expander("🦙 LLaMA Reasoning"):
                            st.write(selected_cls['classifications']['llama']['reasoning'])
                    
                with col2:
                        # Enhanced radar chart
                    fig = create_classification_chart(selected_cls['classifications'], ss.selected_methods)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Top 3 categories (only for fallback methods)
                if not selected_cls['classifications'].get('early_termination', False) and 'top_3_categories' in winner:
                    st.markdown("### 🥇 Top 3 Category Scores")
                    top3_data = []
                    for i, (cat, score) in enumerate(winner['top_3_categories'].items()):
                        display_name = CATEGORY_INFO.get(cat, {}).get('display_name', cat)
                        emoji = CATEGORY_INFO.get(cat, {}).get('emoji', '📄')
                        medal = ['🥇', '🥈', '🥉'][i] if i < 3 else ''
                        top3_data.append({
                                'Rank': medal,
                                'Category': f"{emoji} {display_name}",
                                'Score': f"{score:.1%}"
                            })
                        
                    top3_df = pd.DataFrame(top3_data)
                    st.dataframe(top3_df, hide_index=True, use_container_width=True)

def display_enhanced_classification_tabs():
    tab1, tab2, tab3 = st.tabs(["📊 Enhanced Summary", "🔍 Detailed Classifications", "📄 PDF Viewer"])
        
    with tab1:
        render_enhanced_summary_tab(ss)
        
    with tab2:
        render_detailed_classification_tab(ss)
        
    with tab3:
            # Enhanced PDF Viewer
        if ss.show_pdf:
            st.subheader("📄 Enhanced PDF Viewer")
            st.info("""
                    💡 **Enhanced Navigation Guide:**
                    - Bookmarks are organized by **legal category** for easy navigation
                    - PDF content preserves **original section numbers** (e.g., "5. SECURITY DEPOSIT")
                    - **Buff-colored paragraphs** contain classified legal content (ALL classified paragraphs highlighted)
                    - Each paragraph shows its **legal classification** with enhanced confidence score
                    - **🎯+ [90%+]** = Enhanced keyword match with AND bonuses (90-99% confidence)
                    - **🔍+ [85%+]** = Enhanced fuzzy match with AND bonuses (85-94% confidence)
                    - **🎯 [90%]** = Standard keyword match (90% confidence)
                    - **🔍 [85%]** = Standard fuzzy match (85% confidence)
                    - Buff highlights mark ALL relevant **classified** paragraphs
                    - **Unclassified paragraphs** are included in content but not bookmarked/highlighted
                    - **🏆 Highest scoring paragraph** is highlighted in the summary
                    """)
                
                # Display the PDF
            display_pdf(ss['processed_pdf'], show_viewer=True)
        else:
            st.info("PDF viewer is hidden. Click 'Show Viewer' to display it.")