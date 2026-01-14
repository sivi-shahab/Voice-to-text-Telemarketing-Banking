import os
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from typing import Optional


class PDFBuilder:
    """Utility class for building PDF documents from transcribed text."""
    
    def __init__(self, pagesize=letter):
        self.pagesize = pagesize
        self.width, self.height = pagesize
    
    def create_transcription_pdf(self, transcribed_text: str, audio_filename: Optional[str] = None) -> BytesIO:
        """
        Create a PDF document from transcribed text.
        
        Args:
            transcribed_text (str): The transcribed text to include in the PDF
            audio_filename (str, optional): The original audio filename
            
        Returns:
            BytesIO: PDF content as bytes buffer
        """
        pdf_buffer = BytesIO()
        c = canvas.Canvas(pdf_buffer, pagesize=self.pagesize)
        
        # Set font and size
        c.setFont("Helvetica", 12)
        
        # Add title and header information
        self._add_header(c, audio_filename)
        
        # Add transcribed text with word wrapping
        self._add_transcribed_text(c, transcribed_text)
        
        c.save()
        pdf_buffer.seek(0)
        return pdf_buffer
    
    def _add_header(self, canvas_obj: canvas.Canvas, audio_filename: Optional[str] = None):
        """Add header information to the PDF."""
        # Add title
        canvas_obj.drawString(1 * inch, self.height - 1 * inch, "Transcription Report")
        
        # Add audio filename if provided
        if audio_filename:
            canvas_obj.drawString(1 * inch, self.height - 1.2 * inch, f"Audio File: {audio_filename}")
        else:
            canvas_obj.drawString(1 * inch, self.height - 1.2 * inch, "Audio File: audio")
        
        # Add separator line
        canvas_obj.drawString(1 * inch, self.height - 1.4 * inch, "-" * 50)
    
    def _add_transcribed_text(self, canvas_obj: canvas.Canvas, transcribed_text: str):
        """Add transcribed text to the PDF with proper word wrapping and pagination."""
        left_margin = 1 * inch
        right_margin = 1 * inch
        y_position = self.height - 1.6 * inch
        line_height = 0.2 * inch
        max_width = self.width - left_margin - right_margin
        
        # Process text paragraph by paragraph (preserve existing newlines)
        paragraphs = transcribed_text.split('\n')
        for paragraph in paragraphs:
            if paragraph.strip() == "":
                # Blank line -> add vertical space
                y_position -= line_height
                if y_position < 1 * inch:
                    self._add_new_page(canvas_obj)
                    y_position = self.height - 1 * inch
                continue
            
            words = paragraph.split(" ")
            current_line = ""
            
            for word in words:
                # If a single word is longer than the max width, split it
                if canvas_obj.stringWidth(word, "Helvetica", 12) > max_width:
                    long_word_chunks = self._split_word_to_fit(canvas_obj, word, max_width)
                else:
                    long_word_chunks = [word]
                
                for chunk in long_word_chunks:
                    test_line = (current_line + " " + chunk) if current_line else chunk
                    if canvas_obj.stringWidth(test_line, "Helvetica", 12) <= max_width:
                        current_line = test_line
                    else:
                        # Draw current line and start a new one with the chunk
                        canvas_obj.drawString(left_margin, y_position, current_line)
                        y_position -= line_height
                        if y_position < 1 * inch:
                            self._add_new_page(canvas_obj)
                            y_position = self.height - 1 * inch
                        current_line = chunk
            
            # Draw any remaining text in the current line
            if current_line:
                canvas_obj.drawString(left_margin, y_position, current_line)
                y_position -= line_height
                if y_position < 1 * inch:
                    self._add_new_page(canvas_obj)
                    y_position = self.height - 1 * inch
    
    def _split_word_to_fit(self, canvas_obj: canvas.Canvas, word: str, max_width: float):
        """Split an overly long word into chunks that fit the max width."""
        chunks = []
        start_idx = 0
        while start_idx < len(word):
            # Binary search for the longest substring that fits
            low = 1
            high = len(word) - start_idx
            best = 1
            while low <= high:
                mid = (low + high) // 2
                substr = word[start_idx:start_idx + mid]
                if canvas_obj.stringWidth(substr, "Helvetica", 12) <= max_width:
                    best = mid
                    low = mid + 1
                else:
                    high = mid - 1
            chunks.append(word[start_idx:start_idx + best])
            start_idx += best
        return chunks
    
    def _add_new_page(self, canvas_obj: canvas.Canvas):
        """Add a new page to the PDF."""
        canvas_obj.showPage()
        canvas_obj.setFont("Helvetica", 12)


def create_transcription_pdf(transcribed_text: str, audio_filename: Optional[str] = None) -> BytesIO:
    """
    Convenience function to create a transcription PDF.
    
    Args:
        transcribed_text (str): The transcribed text to include in the PDF
        audio_filename (str, optional): The original audio filename
        
    Returns:
        BytesIO: PDF content as bytes buffer
    """
    builder = PDFBuilder()
    return builder.create_transcription_pdf(transcribed_text, audio_filename)
