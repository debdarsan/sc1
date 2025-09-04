import datetime
import io
import os
import pandas as pd
import zipfile

def generate_bookmark_csv_bytes(data, attachment_name):

    field_name = list(data.keys())[0]
    paragraphs = data[field_name]['paragraphs']
    contract_id, extension = os.path.splitext(attachment_name)
    attachment_key = f"{contract_id}_bkmrk{extension}"

    # Prepare the data rows
    rows = []
    top_paragraph = filter_top_confidence_paragraph(paragraphs)
    bookmark = f"{attachment_name}/{field_name}_{top_paragraph['id']}"
    rows.append({
        'Contract_ID': contract_id,
        'Attachment_Name': attachment_name,
        'Attachment_Key': attachment_key,
        'Field_Name': field_name,
        'Bookmark': bookmark
    })

    # Convert to DataFrame
    df = pd.DataFrame(rows)

    # Convert to CSV string using ^ as separator
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, sep='^', index=False, encoding='utf-8')
    
    # Get byte representation
    return csv_buffer.getvalue().encode('utf-8')


def generate_zip_from_pdf_and_csv(pdf_bytes, csv_bytes, attachment_name):
    """
    Generate a zip file containing the PDF and CSV bytes.
    """
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add PDF file
        pdf_filename = f"{attachment_name}.pdf"
        zip_file.writestr(pdf_filename, pdf_bytes)
        
        # Add CSV file
        csv_filename = f"{attachment_name}_bookmarks.csv"
        zip_file.writestr(csv_filename, csv_bytes)
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def filter_top_confidence_paragraph(paragraphs):

    if not paragraphs:
        return None
    # Find the paragraph with the highest confidence
    top_paragraph = max(paragraphs, key=lambda para: para.get('confidence', 0))
    if top_paragraph is not None and top_paragraph['confidence'] > 0.85:
        return top_paragraph
    else:
        return None