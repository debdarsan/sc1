import os
import streamlit as st
from session_states import ss
from contract_classifiers.base import LlamaLocalClassifier
from consts.ui import METHOD_NAMES

def show_sidebar():
    with st.sidebar:
            # Processing options section at the top of sidebar
            st.header("⚙️ Processing Options")
            
            # ENHANCED: Default to "All" for number of paragraphs to highlight
            top_n_option = st.selectbox(
                "Number of paragraphs to highlight per category:",
                options=['1', '2', '3', '4', '5', '10', 'All'],
                index=6,  # CHANGED: Default to 'All' (index 6)
                help="Select how many top paragraphs to highlight and bookmark in each category"
            )
            
            # Convert to integer or None for 'All'
            if top_n_option == 'All':
                top_n = None
                st.success("📌 ALL classified paragraphs will be highlighted in buff color")
            else:
                top_n = int(top_n_option)
                st.info(f"📌 Top {top_n} paragraphs per category will be highlighted in buff color")
            
            # LLM Provider selection - only show if LLM support is available
            if ss.LLM_SUPPORT:
                llm_options = []
                default_index = 0
                
                # Prioritize LLaMA as default
                if ss.LLAMA_CLASSIFIER_AVAILABLE:
                    llm_options.append('llama')
                    default_index = 0  # LLaMA is first choice
                
                llm_options.append('openai')
                
                # If LLaMA not available, OpenAI becomes default
                if not ss.LLAMA_CLASSIFIER_AVAILABLE:
                    default_index = 0
                
                llm_provider = st.selectbox(
                    "LLM Classification Provider:",
                    options=llm_options,
                    index=default_index,  # Default to LLaMA if available, otherwise OpenAI
                    help="Select LLM provider for enhanced classification (fallback only)"
                )
                
                if llm_provider == 'openai':
                    api_key = st.text_input("OpenAI API Key:", type="password", 
                                        help="Enter your OpenAI API key")
                    if api_key:
                        os.environ['OPENAI_API_KEY'] = api_key
                    else:
                        st.warning("⚠️ OpenAI API key required for OpenAI provider")
                elif llm_provider == 'llama':
                    # LLaMA configuration
                    llama_model = st.text_input(
                        "LLaMA Model:",
                        value="llama3.2:3b",
                        help="Model name in Ollama"
                    )
                    ss.llama_model = llama_model
                    
                    ollama_url = st.text_input(
                        "Ollama URL:",
                        value="http://localhost:11434",
                        help="URL of your Ollama server"
                    )
                    ss.ollama_url = ollama_url
                    
                    # Test connection button
                    if st.button("Test LLaMA Connection"):
                        with st.spinner("Testing LLaMA connection..."):
                            test_classifier = LlamaLocalClassifier(llama_model, ollama_url)
                            if test_classifier.available:
                                st.success(f"✅ Connected to LLaMA: {test_classifier.model_name}")
                                
                                # Test classification
                                test_text = "This agreement shall terminate upon thirty days written notice by either party."
                                test_result = test_classifier.classify_content(test_text)
                                
                                if test_result.get('success'):
                                    st.info(f"Test classification successful!")
                                    st.write(f"- Category: {test_result.get('category')}")
                                    st.write(f"- Confidence: {test_result.get('confidence')}")
                                    st.write(f"- Reasoning: {test_result.get('reasoning', 'N/A')[:100]}...")
                                else:
                                    st.warning(f"Connection OK but test classification failed: {test_result.get('error')}")
                            else:
                                st.error("❌ Failed to connect to LLaMA")
                                debug_info = test_classifier.get_debug_info()
                                if debug_info.get("errors"):
                                    st.error("Recent errors:")
                                    for error in debug_info["errors"][-3:]:
                                        st.error(f"• {error}")
                                st.info("Make sure Ollama is running and the model is pulled.")
                    
                    st.info("💡 Enable 'LLaMA Local' method below to use LLaMA for fallback classification")
            else:
                st.warning("🚫 **LLM providers unavailable** - missing ML dependencies")
                st.info("Install PyTorch and transformers to enable LLM classification")
                llm_provider = None
            
            # Store processing options in session state
            ss['top_n'] = top_n
            ss['llm_provider'] = llm_provider
            
            if not ss.LLM_SUPPORT:
                st.warning("⚠️ **Limited Mode Active**")
                st.info("Classification will use enhanced keyword + fuzzy matching with 90% + 1% AND keyword scoring")
            else:
                st.success("🎉 **Full Mode Available**")
                st.info("All classification methods available with enhanced 90% + 1% AND keyword scoring")
            
            st.markdown('---')
            # Method selection
            st.header("🔧 Classification Methods")
            st.markdown("Select which methods to use for classification:")
            st.caption("💡 Enhanced methods: Keyword (90%+1%) → Fuzzy (85%+1%) → Other methods")
            
            # Show only available methods
            available_methods = []
            unavailable_methods = []
            
            # Add keyword and fuzzy as always available
            available_methods.append(('keyword', 'Enhanced Keyword Search', 'Enhanced keyword matching with 90% + 1% per AND keyword scoring'))
            available_methods.append(('fuzzy', 'Enhanced Fuzzy Matching', 'Similarity-based matching with 85% + 1% per AND keyword scoring'))
            
            for method, display_name in METHOD_NAMES.items():
                if method in ['keyword', 'fuzzy']:
                    continue  # Already added above
                
                # Check availability
                if method == 'llama':
                    if ss.LLAMA_CLASSIFIER_AVAILABLE:
                        available_methods.append((method, display_name, "Local LLaMA model via Ollama"))
                    else:
                        unavailable_methods.append((method, display_name, "LLaMA not available - install Ollama"))
                elif method in ['llm'] and not ss.LLM_SUPPORT:
                    unavailable_methods.append((method, display_name, "Requires PyTorch/Transformers"))
                elif method in ['legal_bert', 'embedding', 'ner', 'dep_parsing', 'ontology', 'rst'] and not ss.LLM_SUPPORT:
                    unavailable_methods.append((method, display_name, "Requires ML dependencies"))
                else:
                    available_methods.append((method, display_name, f"Use {display_name} for classification"))
            
            # Select/Deselect buttons for available methods only
            if available_methods:
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("Select All"):
                        ss.selected_methods = [m[0] for m in available_methods]
                with col2:
                    if st.button("Deselect All"):
                        ss.selected_methods = []
            
            # Show available methods
            if available_methods:
                st.markdown("**✅ Available Methods:**")
                selected_methods = []
                
                # Group methods by type
                st.markdown("**🎯 Enhanced Priority Methods (Applied First):**")
                for method, display_name, help_text in available_methods[:2]:  # keyword and fuzzy
                    checked = st.checkbox(
                        display_name,
                        value=method in ss.selected_methods,
                        key=f"method_{method}",
                        help=help_text
                    )
                    
                    if checked:
                        selected_methods.append(method)
                        
                        # Show fuzzy threshold slider if fuzzy is selected
                        if method == 'fuzzy':
                            fuzzy_threshold = st.slider(
                                "Fuzzy Similarity Threshold",
                                min_value=0.5,
                                max_value=0.9,
                                value=ss.fuzzy_threshold,
                                step=0.05,
                                help="Minimum similarity score for fuzzy matches (base 85% + 1% per AND keyword)"
                            )
                            ss.fuzzy_threshold = fuzzy_threshold
                
                st.markdown("**🤖 Fallback Methods (If Priority Methods Fail):**")
                for method, display_name, help_text in available_methods[2:]:  # all other methods
                    checked = st.checkbox(
                        display_name,
                        value=method in ss.selected_methods,
                        key=f"method_{method}",
                        help=help_text
                    )
                    
                    if checked:
                        selected_methods.append(method)
                
                ss.selected_methods = selected_methods
                st.info(f"✅ {len(selected_methods)} methods selected")
            else:
                st.warning("⚠️ No methods available.")
                ss.selected_methods = []
            
            # Show unavailable methods
            if unavailable_methods:
                st.markdown("**❌ Unavailable Methods:**")
                for method, display_name, reason in unavailable_methods:
                    st.write(f"  ❌ {display_name} - {reason}")
            
            st.markdown('---')
            
            # Enhanced AND conditions info
            with st.expander("🎯 Enhanced AND Conditions"):
                st.markdown("""
                **Simplified Scoring Examples:**
                
                **FORCE_MAJEURE_WAIVER:**
                - Primary: "force majeure waiver" = 90%
                - + "hours" found = 91%
                - + "liability" found = 92%
                - + "obligations" found = 93%
                
                **LATENCY_WAIVER:**
                - Primary: "latency waiver" = 90%
                - + "hours" found = 91%
                - + "milliseconds" found = 92%
                - + "response" found = 93%
                - + "performance" found = 94%
                
                **SLA_PENALTIES:**
                - Primary: "sla penalty" = 90%
                - + "timeline" found = 91%
                - + "schedule" found = 92%
                - + "deadline" found = 93%
                - + "deployment" found = 94%
                
                **Key Rules:**
                1. AND keywords only searched if primary keyword found
                2. Each AND keyword adds exactly 1%
                3. Maximum final score capped at 99%
                4. Clear, predictable scoring system
                """)
            
            with st.expander("📖 How to Use"):
                st.markdown("""
                        1. **Upload** your PDF contract
                        2. **Select** enhanced classification methods (above) 
                        3. **Process** to extract and classify paragraphs with 90% + 1% scoring
                        4. **View** the enhanced PDF with:
                        - 📑 Legal category bookmarks for navigation
                        - 🌾 Buff highlights on ALL classified paragraphs
                        - 📊 Enhanced confidence scores with 90% + 1% AND keyword bonuses
                        - 🎯+ Enhanced keyword match indicators (90-99%)
                        - 🔍+ Enhanced fuzzy match indicators (85-94%)
                        - 🏆 Highest scoring paragraph identification
                        - 🎯 Original section structure preserved

                        **Navigation Tips:**
                        - Use the bookmark panel (📑) in your PDF viewer
                        - Bookmarks are organized by legal category
                        - Buff-colored paragraphs contain legal classifications
                        - PDF content preserves original section numbers
                        - Each paragraph shows its legal classification
                        - 🎯+ = Enhanced keyword match (90% + AND bonuses), 🔍+ = Enhanced fuzzy match (85% + AND bonuses)
                        - Check the "Highest Scoring Paragraph" section for the best match
                        """)
            
            with st.expander("🎯 Enhanced Features"):
                active_features = [
                    "**90% Base + 1% per AND Keyword Scoring**",
                    "**Highest Scoring Paragraph Identification**", 
                    "**Smart AND Keyword Detection**",
                    "**75% Confidence Threshold for Fallback Methods**",
                    "**ALL Paragraphs Highlighted by Default**", 
                    "**Smart Filtering: Unclassified paragraphs excluded from bookmarks/highlights**", 
                    "**Preserves Original Structure**",
                    "**Legal Clause Categories**",
                    "**Smart Early Termination**",
                    "**PDF Processing & Bookmarks**",
                    "**Real-time Progress Tracking**",
                    "**Enhanced Scoring Statistics**"
                ]
                
                if ss.LLM_SUPPORT:
                    active_features.extend([
                        "**Advanced ML Classification Methods**",
                        "**LLM Enhancement (OpenAI)**"
                    ])
                
                if ss.LLAMA_CLASSIFIER_AVAILABLE:
                    active_features.append("**Local LLaMA Support**")
                
                for feature in active_features:
                    st.markdown(f"- {feature}")
                
                # Show what's not available
                inactive_features = []
                if not ss.LLM_SUPPORT:
                    inactive_features.extend([
                        "Advanced ML Methods (requires PyTorch)",
                        "LLM Enhancement (requires dependencies)"
                    ])
                
                if not ss.LLAMA_CLASSIFIER_AVAILABLE:
                    inactive_features.append("Local LLaMA (requires Ollama)")
                
                if inactive_features:
                    st.markdown("**Currently Unavailable:**")
                    for feature in inactive_features:
                        st.markdown(f"- ❌ {feature}")
            
            # Show current classification pipeline
            with st.expander("📊 Enhanced Classification Pipeline"):
                pipeline_steps = []
                if 'keyword' in ss.selected_methods:
                    pipeline_steps.append("1. 🎯+ Enhanced Keyword Search (90% base + 1% per AND keyword)")
                
                if 'fuzzy' in ss.selected_methods:
                    threshold = ss.fuzzy_threshold
                    step_num = len(pipeline_steps) + 1
                    pipeline_steps.append(f"{step_num}. 🔍+ Enhanced Fuzzy Matching ({threshold:.0%} similarity + 1% per AND keyword)")
                
                # Count other methods
                other_methods = [m for m in ss.selected_methods if m not in ['keyword', 'fuzzy']]
                if other_methods:
                    step_num = len(pipeline_steps) + 1
                    pipeline_steps.append(f"{step_num}. 🤖 Fallback Methods ({len(other_methods)} methods)")
                    pipeline_steps.append("   ⚠️ Auto-UNCLASSIFIED if weighted average ≤ 75%")
                
                if pipeline_steps:
                    for step in pipeline_steps:
                        st.write(step)
                else:
                    st.warning("⚠️ No methods selected! Please select at least one classification method.")
                
                # Show scoring examples
                st.markdown("**📈 Scoring Examples:**")
                st.markdown("""
                - Primary keyword only: **90%**
                - Primary + 1 AND keyword: **91%**  
                - Primary + 2 AND keywords: **92%**
                - Primary + 3 AND keywords: **93%**
                - Primary + 4 AND keywords: **94%**
                - Primary + 5+ AND keywords: **95%+** (up to 99% max)
                """)
                
                # Warnings based on selection
                if 'keyword' not in ss.selected_methods and 'fuzzy' not in ss.selected_methods:
                    st.warning("⚠️ No priority methods selected. Classification will rely entirely on fallback methods.")
                elif 'keyword' not in ss.selected_methods:
                    st.info("ℹ️ Enhanced keyword search disabled. Fuzzy matching will be the first method tried.")
                elif 'fuzzy' not in ss.selected_methods:
                    st.info("ℹ️ Enhanced fuzzy matching disabled. Only exact keyword matches will trigger early termination.")
                
                # LLaMA note if selected
                if 'llama' in ss.selected_methods:
                    st.warning("🦙 LLaMA Note: Confidence scores may vary due to category mapping differences. The model is optimized for telecom-specific categories but will adapt to legal contract categories.")