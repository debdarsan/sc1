
import datetime
import io
import os
import zipfile
import pandas as pd


def generate_multiple_bookmark_csv_bytes(data_dict):
    """
    Generate CSV bytes from a dictionary of attachment_name: data pairs.
    
    Args:
        data_dict: Dictionary where keys are attachment_names and values are data objects
    """
    # Prepare the data rows for all attachments
    rows = []
    
    for attachment_name, data in data_dict.items():
        for field_name, data in data.items():
            paragraphs = data['paragraphs']
            full_contract_name, extension = os.path.splitext(attachment_name)
            contract_id = extract_contract_id(full_contract_name)
            attachment_key = f"{full_contract_name}_bkmrk{extension}"
            smt_ckt_field_name = get_smart_ckt_field_name(field_name)

            # Add rows for this attachment
            top_paragraph = filter_top_confidence_paragraph(paragraphs)
            if not top_paragraph: continue
            bookmark = f"{attachment_name}/{smt_ckt_field_name}_{top_paragraph['id']}"
            rows.append({
                'Contract_ID': contract_id,
                'Attachment_Name': attachment_name,
                'Attachment_Key': attachment_key,
                'Field_Name': smt_ckt_field_name,
                'Bookmark': bookmark
            })

    # Convert to DataFrame
    df = pd.DataFrame(rows)

    # Convert to CSV string using ^ as separator
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, sep='^', index=False, encoding='utf-8')
    
    # Get byte representation
    return csv_buffer.getvalue().encode('utf-8')

def generate_master_zip_from_zips_and_csv(zip_data_dict: dict, csv_bytes: bytes) -> bytes:
    """
    Generate a master ZIP file containing:
    - Multiple ZIP files (each with a PDF+CSV)
    - One cumulative CSV file

    Args:
        zip_data_dict (Dict[str, bytes]): Keys are zip file base names (without extension), values are zip file bytes.
        csv_bytes (bytes): Cumulative CSV file bytes to include in the ZIP.

    Returns:
        bytes: The final ZIP archive as bytes.
    """
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as master_zip:
        # Add individual ZIPs
        for zip_name, zip_content in zip_data_dict.items():
            if not zip_name.lower().endswith('.zip'):
                # Separate zip_name into actual file name (without extension)
                zip_name_real = os.path.splitext(zip_name)[0]
                zip_name = f"{zip_name_real}.zip"
            master_zip.writestr(zip_name, zip_content)
        
        # Add the cumulative CSV
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"{timestamp}_bookmarks_cumulative.csv"
        master_zip.writestr(csv_filename, csv_bytes)
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def generate_zip_from_multiple_pdf_and_csv(pdf_data_dict, csv_bytes):
    """
    Generate a zip file containing multiple PDFs and one CSV file.
    
    Args:
        pdf_data_dict: Dictionary where keys are PDF names and values are PDF bytes
        csv_bytes: CSV file bytes to include in the zip
        base_attachment_name: Base name for the CSV file
    """
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add all PDF files
        for pdf_name, pdf_bytes in pdf_data_dict.items():
            pdf_name_without_extension, pdf_extension = os.path.splitext(pdf_name)
            pdf_filename = f"{pdf_name_without_extension}_bkmrk{pdf_extension}"
            zip_file.writestr(pdf_filename, pdf_bytes)
        
        # Add CSV file
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"{timestamp}_bookmarks_{timestamp}.csv"
        zip_file.writestr(csv_filename, csv_bytes)
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def filter_top_confidence_paragraph(paragraphs):

    if not paragraphs:
        return None
    # Find the paragraph with the highest confidence
    return max(paragraphs, key=lambda para: para.get('confidence', 0))


def extract_contract_id(full_contract_name):
    """
    Extract the contract ID from the full contract name.
    
    Args:
        full_contract_name: The full contract name string.
        
    Returns:
        The extracted contract ID as a string.
    """
    if full_contract_name.startswith("{") and "}" in full_contract_name:
        return full_contract_name.split("}")[0][1:]
    return None



def get_smart_ckt_field_name(field: str) -> str:
    FIELD_NAME_MAPPING = {
        "LATENCY_WAIVER": "latency_waiver",
        "FORCE_MAJEURE_WAIVER": "force_majeure_waiver",
        "OFFNET_DEPLOYMENT_SLA_PENALTIES": "off_net_deployment_sla_penalties",
        "ONNET_DEPLOYMENT_SLA_PENALTIES": "on_net_deployment_sla_penalties",
        "DEPLOYMENT_SLA_PENALTIES": "deployment_sla_penalties",
        "PERFORMANCE_PENALTIES": "performance_penalties"
    }
    return FIELD_NAME_MAPPING.get(field.upper, field.lower().replace(" ", "_"))
