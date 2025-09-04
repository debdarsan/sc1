import streamlit as st

def show_enhanced_scoring_info():
    with st.expander("🚀 Enhanced: 90% Base + 1% per AND Keyword Scoring", expanded=False):
        st.markdown("""
        **Enhanced Classification with Simplified AND Conditions:**
        
        1. **🎯 Enhanced Keyword Search (90% + 1% per AND)** - Primary keywords + AND keyword bonuses  
        2. **🔍 Enhanced Fuzzy Matching (85% + 1% per AND)** - Similarity matching + AND keyword bonuses  
        3. **🤖 Advanced Methods (Variable confidence)** - ML/AI methods as fallback
        
        **New Simplified Scoring:**
        - **Base Score**: 90% for exact primary keyword match  
        - **AND Bonus**: +1% for EACH AND keyword found (only checked if primary keyword exists)  
        - **Maximum Score**: 99% (90% base + up to 9% AND bonus)  
        - **Example**: "Force majeure waiver" (90%) + "liability" + "hours" (92% total)
        
        **Confidence Thresholds:**
        - **Enhanced keyword**: 90-99% confidence (automatic acceptance)  
        - **Enhanced fuzzy**: 85-94% confidence (automatic acceptance)  
        - **Fallback methods**: Must average > 75% confidence  
        - **Auto-UNCLASSIFIED**: If weighted average ≤ 75%
        
        **Benefits:**
        - **Clearer scoring** - Easy to understand 90% + 1% system  
        - **Higher precision** - AND conditions reduce false positives  
        - **Better relevance** - Multiple related terms boost confidence  
        - **Fairer distribution** - More granular confidence levels
        """)