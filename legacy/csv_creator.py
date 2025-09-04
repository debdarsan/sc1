import csv
import os

class BookmarkWriter:
    def __init__(self, filename='Bookmarks.csv'):
        self.filename = filename
        self.headers = ['Contract_ID', 'Attachment_Name', 'Attachment_Key', 'Field_Name', 'Bookmark']
        self._ensure_file_exists()

    def _ensure_file_exists(self):
        if not os.path.isfile(self.filename):
            with open(self.filename, mode='w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(self.headers)

    def add_bookmark(self, attachmentName, fieldName, paraNumber):
        contractID, extension = os.path.splitext(attachmentName)
        bookmark = f"{attachmentName}/{fieldName}_{paraNumber}"
        row = [contractID, attachmentName, contractID+"_bkmrk"+extension, fieldName, bookmark]
        with open(self.filename, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(row)