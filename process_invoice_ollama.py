import csv
import gradio as gr

import sys
from typing import List, Optional

# --- LangChain Imports ---
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ollama import chat

# --- Pydantic Imports (for data structure) ---
from pydantic import BaseModel, Field

# --- Constants ---
# LLM to use for Document Classifer using first few lines extracted
DOCUMENT_CLASSIFIER_MODEL="llama3"

# LLM to use for Content Extraction
CONTENT_EXTRACTION_MODEL = "gemma3"


def yes_no_to_bool(user_input: str) -> bool:
    """Converts 'Yes'/'No' string to a boolean, handling case insensitivity."""
    if user_input.lower() == 'yes':
        return True
    elif user_input.lower() == 'no':
        return False
    else:
        # Handle invalid input gracefully, e.g., raise an error or return None
        raise ValueError("Invalid input: Expected 'Yes' or 'No', got '{user_input}'")


# Method to extract text from image
def perform_ocr(image_path):
    prompt = "Extract all text from this image."
    # 1. Prepare the messages for the chat API
    messages = [
        {
            'role': 'user',
            'content': prompt,
            'images': [image_path]  # Pass the image path directly
        }
    ]

    # 2. Send the request to the Ollama server
    try:
        print("Step 1 : Sending Image to Gemma 3 (Ollama) for OCR...")
        
        # We use ollama.chat, which is ideal for this
        response = chat(
            model=CONTENT_EXTRACTION_MODEL,
            messages=messages
        )
        
        # The response is a dictionary, we want the 'content' of the 'message'
        return response['message']['content'].strip()

    except FileNotFoundError:
        print(f"Error: Image file not found at '{image_path}'")
        sys.exit(1)
    except Exception as e:
        print("\n--- ERROR ---")
        print(f"An error occurred: {e}")
        print("\nPlease ensure the Ollama server is running and you have pulled the 'Gemma3' model.")
        print("Run in terminal: ollama pull gemma3")
        sys.exit(1)


# Classify the document
def classify_document(extracted_text):
    # === Step 2: Classify the Extracted Text ===

    print(f"Step 2: Classifying text using {DOCUMENT_CLASSIFIER_MODEL}...")

    # This is the "classifier" prompt.
    # We give it a system instruction and clear examples (few-shot)
    # to make its response accurate and constrained.

    classification_prompt = f"""
    You are a text classification expert. 
    Your task is to determine if the following text is from an invoice.
    Respond with only a single word: "Yes" or "No".

    Here are some examples of text that are invoices:
    - "INVOICE, Bill To: John Smith, Item: Widget, Qty: 10, Total: $100.00"
    - "Invoice Number: 12345, Date: 11/11/2025, Due Date: 12/11/2025, Subtotal: 50.00"

    Here are some examples of text that are NOT invoices:
    - "This is a recipe for baking a cake."
    - "The quick brown fox jumps over the lazy dog."
    - "Meeting Notes: Project Phoenix, Attendees: Alice, Bob, Status: On Track."

    Now, classify this text:
    ---
    {extracted_text}
    ---

    Is this text from an invoice? Respond with only "Yes" or "No".
    """

    try:
        classify_response = chat(
            model=DOCUMENT_CLASSIFIER_MODEL,
            messages=[
                {
                    'role': 'user',
                    'content': classification_prompt
                }
            ],
            options={
                "temperature": 0.0  # Set to 0 for deterministic classification
            }
        )

        classification_result = classify_response['message']['content'].strip()

        print("\n--- Classification Result ---")
        print(f"Is this an invoice?  ->  {classification_result}")
        return classification_result

    except Exception as e:
        print(f"Error during classification: {e}")
        sys.exit(1)


# --- Step 2: Define the JSON Output Structure (Pydantic) ---
# This class defines the exact JSON schema we want the LLM to populate.
# The 'description' in Field() helps the LLM understand what to look for.

class LineItem(BaseModel):
    description: Optional[str] = Field(description="Description of the item or service")
    quantity: Optional[float] = Field(description="Quantity of the item")
    unit_price: Optional[float] = Field(description="Unit price of the item")
    total: Optional[float] = Field(description="Total price for the line item")

class InvoiceData(BaseModel):
    invoice_id: Optional[str] = Field(description="The invoice number or ID")
    vendor_name: Optional[str] = Field(description="The name of the company sending the invoice")
    customer_name: Optional[str] = Field(description="The name of the recipient of the invoice")
    invoice_date: Optional[str] = Field(description="The date the invoice was issued")
    due_date: Optional[str] = Field(description="The date the payment is due")
    total_amount: Optional[float] = Field(description="The total amount due on the invoice")
    tax_amount: Optional[float] = Field(description="The total tax amount on the invoice")
    line_items: Optional[List[LineItem]] = Field(description="A list of all line items on the invoice")


def extract_json(invoice_text):
    # --- Step 3: Configure the Gemma LLM for Extraction ---
    print("Step3 : Converting Raw data to JSON")

    # 1. Set up the PydanticOutputParser
    # This parser takes our 'InvoiceData' model and generates instructions
    # on how the LLM must format its output.
    parser = PydanticOutputParser(pydantic_object=InvoiceData)
    format_instructions = parser.get_format_instructions()

   # 2. Create the Prompt Template
    # We inject the parser's format instructions into the prompt.
    # The LLM will see these instructions and know to output JSON.
    prompt_template_str = """
    You are an expert AI assistant tasked with extracting data from invoice text.
    Your goal is to populate a structured JSON object with the information.

    {format_instructions}

    Here is the invoice text:
    ---
    {invoice_text}
    ---

    Please provide the extracted data in the required JSON format.
    If a field is not present, set its value to null or zero in case a number field.
    """


    json_prompt = ChatPromptTemplate.from_template(prompt_template_str)
    json_model = ChatOllama(model=DOCUMENT_CLASSIFIER_MODEL, temperature=0)

    # 3. Create the chain by piping components together
    # This is the modern LangChain way (using LangChain Expression Language - LCEL)
    # The flow is: (prompt) -> (llm) -> (parser)
    extraction_chain = json_prompt | json_model | parser
    result_json = extraction_chain.invoke( {"format_instructions": format_instructions, "invoice_text": invoice_text})

    return result_json



def process_file(image_file_name):

    # 1. EXTRACT TEXT from Image (OCR)
    doc_text = perform_ocr(image_path=image_file_name)

    print(f"Extracted Data : {doc_text}")
    # 2. CLASSIFY if uploading document is Invoice
    is_an_invoice = classify_document(doc_text)
    
    if not yes_no_to_bool(is_an_invoice):
        print(f"SKIPPED: '{image_file_name}' is not classified as an invoice.")
        result_obj = {
            "doc_text" : doc_text,
            "is_an_invoice": is_an_invoice,
            "invoice_data" : ""
        }
        return result_obj
    
    print(f"SUCCESS: '{image_file_name}' is an invoice. Proceeding to extraction.")

    # 2. EXTRACT
    try:
        # Invoke the chain. The input key "invoice_text" must match
        # the 'input_variables' in our PromptTemplate.
        extracted_data: InvoiceData = extract_json(doc_text)
        print(f"SUCCESS: Extracted data from '{image_file_name}'.")
        
        print(f"Extracted Data : {extracted_data}")
    except Exception as e:
        # This catch block handles errors during extraction OR parsing.
        # E.g., if the LLM produces malformed JSON that Pydantic can't parse.
        print(f"ERROR: Failed to extract/parse data from '{image_file_name}': {e}")

    result_obj = {
        "doc_text" : doc_text,
        "is_an_invoice": is_an_invoice,
        "invoice_data" : extracted_data,
        "csv_file_name" : generate_csv(extracted_data)
    }    
    
    return result_obj

# Create a function that process the Invoice Data to generate a CSV file where the header 
# fields are repated for each line item.
def generate_csv(invoice_data):
    # Get the header fields from the InvoiceData model
    header_fields = InvoiceData.model_fields.keys()
    # Create a CSV file with the header fields
    csv_file_name = 'invoice.csv'
    with open(csv_file_name, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header_fields)
        # Write the line item data to the CSV file
        for line_item in invoice_data.line_items:
            writer.writerow([line_item.description, line_item.quantity, line_item.unit_price, line_item.total])
    print(f"CSV file generated successfully: {csv_file_name}")
    return csv_file_name
    

# Create the Gradio interface
demo = gr.Interface(
    fn=process_file,
    inputs=gr.Image(label="Upload your image", type="filepath"), # Input component
    outputs=gr.JSON(label="Generated Text Output"),      # Output component
    title="OCR Invoice Images",
    description="Upload an image to get a text description (placeholder example)."
)

if __name__ == "__main__":
    # Launch the app
    demo.launch()

