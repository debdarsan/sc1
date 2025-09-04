import streamlit as st
from typing import Any, Callable, Tuple, Dict, List
import io
import csv
import zipfile
import os

def generate_bkmrk_csv_bytes(bookmarks: dict, attachment_name: str) -> bytes:
    """
    Generate a ^-separated CSV from a dictionary of HighlightedBookmark objects, and return as bytes.

    Args:
        bookmarks (dict): Dictionary where keys are categories and values are lists of HighlightedBookmark objects.
        attachment_name (str): The name of the attachment (used in Bookmark and Attachment_Key).

    Returns:
        bytes: The CSV content as bytes.
    """
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=['Contract_ID', 'Attachment_Name', 'Attachment_Key', 'Field_Name', 'Bookmark'],
        delimiter='^'
    )
    
    writer.writeheader()

    # Process each category and its bookmarks
    for category, bookmark_list in bookmarks.items():
        if bookmark_list:  # Check if the list is not empty
            # Each entry is a HighlightedBookmark with a single paragraph in para_info
            bookmark = bookmark_list[0]
            title = bookmark.title or "NOT_FOUND"

            # para_info represents a single paragraph dict
            original_attachment_complete = attachment_name
            original_attachment_name, original_attachment_extension = os.path.splitext(original_attachment_complete)
            bkmrk_attachment_complete = original_attachment_name + "_bkmrk.pdf"

            writer.writerow({
                'Contract_ID': get_contract_id(attachment_name),
                'Attachment_Name': attachment_name,
                'Attachment_Key': f"{attachment_name}_bkmrk.pdf",
                'Field_Name': category,
                'Bookmark': f"{attachment_name}/{title}"
            })

    return output.getvalue().encode('utf-8')

def package_pdf_and_csv_as_zip(pdf_bytes: bytes, csv_bytes: bytes, pdf_filename: str, csv_filename: str) -> bytes:
    """
    Create a ZIP archive in-memory containing the PDF and CSV files.

    Args:
        pdf_bytes (bytes): Byte content of the PDF file.
        csv_bytes (bytes): Byte content of the CSV file.
        pdf_filename (str): Desired filename for the PDF inside the ZIP (e.g., 'MyContract.pdf').
        csv_filename (str): Desired filename for the CSV inside the ZIP (e.g., 'bookmarks.csv').

    Returns:
        bytes: The ZIP file content as bytes.
    """
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, mode='w', compression=zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr(pdf_filename, pdf_bytes)
        zip_file.writestr(csv_filename, csv_bytes)
    
    zip_buffer.seek(0)
    return zip_buffer.read()

def run_enhanced_classification_with_status_updates(
    pdf_content: Any,
    file_name: str,
    top_n: int,
    llm_provider: Any,
    ss: Any,
    extract_and_classify_with_progress: Callable[[Any, Any, Any, Callable[[str, int, int], None]], Tuple[Any, Any]],
    EnhancedTelecomContractClassifier: Any,
    organize_by_category: Callable[[Any, Any], Tuple[Dict[str, List[Any]], Any]],
    create_bookmarked_pdf_with_highlights: Callable[[Any, Dict[str, List[Any]], int], Tuple[bytes, int]]
) -> Tuple[Any, Any, Dict[str, List[Any]], Any, bytes, int]:
    with st.status("Analyzing contract with enhanced cascading classification...", expanded=True) as status:
        # Create containers for dynamic progress updates
        extraction_container = st.empty()
        classification_container = st.empty()
        progress_bar_container = st.empty()
        progress_bar = None

        def progress_callback(message: str, current: int, total: int):
            nonlocal progress_bar
            if "Extracting" in message or "page" in message:
                extraction_container.write(f"📄 {message}")
            elif "Classifying" in message:
                classification_container.write(f"🎯+ {message}")
            if total > 0:
                progress = current / total
                if progress_bar is None:
                    progress_bar = progress_bar_container.progress(progress)
                else:
                    progress_bar.progress(progress)

        # Initial message
        extraction_container.write("📄 Preparing to extract paragraphs...")

        # Choose LLM if supported
        selected_llm_provider = llm_provider if ss.LLM_SUPPORT else None

        # Create classifier instance
        classifier = EnhancedTelecomContractClassifier(
            llm_provider=selected_llm_provider, 
            selected_methods=ss.selected_methods
        )
        ss['classifier_instance'] = classifier

        # Run extraction + classification with progress callback
        extracted_data, classifications = extract_and_classify_with_progress(
            pdf_content,
            selected_llm_provider,
            ss.selected_methods,
            progress_callback
        )

        classification_container.write("🎯+ Enhanced cascading classification complete!")

        if progress_bar:
            progress_bar.progress(1.0)

        # Post-processing
        st.write("📊 Organizing by legal categories...")
        category_paragraphs, full_classifications = organize_by_category(extracted_data, classifications)

        st.write("✨ Creating bookmarked PDF with buff highlights (ALL paragraphs)...")
        pdf_bytes, highlight_count, highlited_bookmarks = create_bookmarked_pdf_with_highlights(
            extracted_data,
            category_paragraphs,
            top_n,
            original_pdf_bytes=ss['original_pdf_bytes']
        )
        csv_bytes = generate_bkmrk_csv_bytes(highlited_bookmarks, file_name)

        # Split file_name into base name and extension
        import os
        base_file_name, file_extension = os.path.splitext(file_name)
        zip_data = package_pdf_and_csv_as_zip(
            pdf_bytes=pdf_bytes,
            csv_bytes=csv_bytes,
            pdf_filename=f"{base_file_name}_bkmrk.pdf",
            csv_filename=f"{base_file_name}_bkmrk.csv"
        )
        if status:
            status.update(label="✅ Enhanced processing complete!", state="complete", expanded=False)

        return extracted_data, classifications, category_paragraphs, full_classifications, pdf_bytes, csv_bytes, zip_data, highlight_count

def get_contract_id(full_contract_name):
    """
    Extract the contract ID from the full contract name.
    
    Args:
        full_contract_name: The full contract name string.
        
    Returns:
        The extracted contract ID as a string.
    """
    if full_contract_name.startswith("{") and "}" in full_contract_name:
        return full_contract_name.split("}")[0][1:]
    return 1
