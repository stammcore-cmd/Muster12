#!/usr/bin/env python3
"""
Simple Medical Form OCR Extraction Script
Basic, reliable version that detects fields and extracts text
"""

import cv2
import json
import numpy as np
from ultralytics import YOLO
from PIL import Image
import pytesseract
import argparse
import os
import re
from pathlib import Path
from typing import Dict, Any

# Medical form field classes (must match training order)
FIELD_CLASSES = {
    0: "krankenkasse",
    1: "first_name",
    2: "last_name",
    3: "patient_address_street",
    4: "patient_address_city",
    5: "birth_date",
    6: "kostentraeger_kennzeichen",
    7: "versicherten_nr",
    8: "status",
    9: "betriebsstaetten_nr",
    10: "arzt_nr",
    11: "datum",
    12: "icd_code_1",
    13: "icd_code_2",
    14: "icd_code_3",
    15: "icd_code_4",
    16: "doctor_name",
    17: "doctor_address",
    18: "doctor_city"
}


def clean_text(text: str) -> str:
    """Clean irrelevant characters from text fields"""
    if not text:
        return ""

    # Remove leading/trailing special characters
    text = text.strip()

    # Remove common OCR artifacts and irrelevant characters
    chars_to_remove = ['~', '|', '-', '_', '£', '€', '$', '@', '#', '%', '&', '*', '+', '=', '<', '>', '?', '/', '\\']

    # Remove these characters from both ends and anywhere in the string for certain fields
    for char in chars_to_remove:
        text = text.replace(char, '')

    # Clean up extra spaces
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    # Fix common OCR errors
    text = text.replace('Strae', 'Straße')  # German umlaut fix
    text = text.replace('KéIn', 'Köln')     # OCR fix for Köln
    text = text.replace('KéIn', 'Köln')     # Alternative fix

    return text


def clean_icd_code(icd_code: str) -> str:
    """Clean ICD codes specifically"""
    if not icd_code:
        return ""

    # Remove special characters
    icd_code = icd_code.replace('£', 'E')  # Common OCR error
    icd_code = re.sub(r'[^\w\.]', '', icd_code)  # Keep only word chars and dots

    return icd_code.strip()


def extract_house_number(address_street: str) -> str:
    """Extract house number from patient_address_street (last number in string)"""
    # Find all numbers in the string and take the last one
    numbers = re.findall(r'\d+', address_street)
    return numbers[-1] if numbers else ""


def extract_postal_code(address_city: str) -> str:
    """Extract postal code from patient_address_city (first number field)"""
    # Split by space and take the first part if it's numeric
    parts = address_city.split()
    if parts and parts[0].isdigit():
        return parts[0]
    return ""


def extract_city_name(address_city: str) -> str:
    """Extract city name from patient_address_city (last part without numbers)"""
    # Split by space and take all parts except the first if it's numeric
    parts = address_city.split()
    if parts and parts[0].isdigit():
        return " ".join(parts[1:])
    return address_city


def extract_doctor_title(doctor_name: str) -> str:
    """Extract title from doctor_name (everything before first name)"""
    # Split by spaces and look for common titles
    parts = doctor_name.split()
    title_parts = []

    for part in parts:
        if part in ["Dr.", "Prof.", "Dr", "Prof"]:
            title_parts.append(part)
        elif "." in part and len(part) <= 5:  # Likely title like "Med."
            title_parts.append(part)
        elif part == "Med":  # Handle "Med" as part of title
            title_parts.append(part)
        else:
            break

    return " ".join(title_parts)


def extract_doctor_first_name(doctor_name: str) -> str:
    """Extract first name from doctor_name"""
    parts = doctor_name.split()
    title = extract_doctor_title(doctor_name)
    title_parts = title.split() if title else []

    # Remove title parts from the beginning
    remaining_parts = parts[len(title_parts):]

    # First name is typically the first remaining part
    return remaining_parts[0] if remaining_parts else ""


def extract_doctor_last_name(doctor_name: str) -> str:
    """Extract last name from doctor_name"""
    parts = doctor_name.split()
    title = extract_doctor_title(doctor_name)
    title_parts = title.split() if title else []

    # Remove title parts from the beginning
    remaining_parts = parts[len(title_parts):]

    # Last name is typically the last remaining part
    return remaining_parts[-1] if remaining_parts else ""


def transform_layout(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Transform flat layout_2.json structure to nested layout.json structure"""

    # Clean the input data first
    cleaned_data = {}
    for key, value in input_data.items():
        if isinstance(value, str):
            if key.startswith('icd_code'):
                cleaned_data[key] = clean_icd_code(value)
            else:
                cleaned_data[key] = clean_text(value)
        else:
            cleaned_data[key] = value

    # Extract ICD codes and concatenate them
    icd_codes = []
    for i in range(1, 5):  # icd_code_1 through icd_code_4
        icd_key = f"icd_code_{i}"
        if icd_key in cleaned_data and cleaned_data[icd_key]:
            icd_codes.append(cleaned_data[icd_key])

    pflege_info = " ".join(icd_codes) if icd_codes else ""

    # Build the transformed structure
    transformed = {
        "Select from [KostentrID]": {
            "Abkzg": cleaned_data.get("krankenkasse", "").replace(" ", "")[:3].upper(),  # First 3 letters, uppercase
            "Name1": cleaned_data.get("krankenkasse", ""),
            "KassenNr": int(cleaned_data.get("kostentraeger_kennzeichen", "0")),
            "IK": int("10" + cleaned_data.get("kostentraeger_kennzeichen", "0"))  # Add 10 prefix
        },
        "Select [KlientID]": {
            "Nachname": cleaned_data.get("last_name", ""),
            "vorname": cleaned_data.get("first_name", ""),
            "HausNr": extract_house_number(cleaned_data.get("patient_address_street", "")),
            "PLZ": extract_postal_code(cleaned_data.get("patient_address_city", "")),
            "Ort": extract_city_name(cleaned_data.get("patient_address_city", "")),
            "VersichertenNr": cleaned_data.get("versicherten_nr", ""),
            "Geburtsdatum": cleaned_data.get("birth_date", ""),
            "PflegeInfo": pflege_info
        },
        "Select from [ArztID]": {
            "BetriebsstaettenNr": cleaned_data.get("betriebsstaetten_nr", ""),
            "KassenarztNr": cleaned_data.get("arzt_nr", ""),
            "Nachname": extract_doctor_last_name(cleaned_data.get("doctor_name", "")),
            "vorname": extract_doctor_first_name(cleaned_data.get("doctor_name", "")),
            "Titel": extract_doctor_title(cleaned_data.get("doctor_name", "")),
            "PLZ": int(extract_postal_code(cleaned_data.get("doctor_city", ""))) if extract_postal_code(cleaned_data.get("doctor_city", "")) else 0,
            "Ort": extract_city_name(cleaned_data.get("doctor_city", "")),
            "Strasse": cleaned_data.get("doctor_address", "")
        }
    }

    return transformed

def preprocess_for_ocr(image):
    """Simple preprocessing for OCR"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Simple thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh

def extract_text_from_region(image, bbox):
    """Extract text from a specific region using OCR"""
    try:
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Ensure coordinates are within image bounds
        height, width = image.shape[:2]
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))

        # Extract region
        region = image[y1:y2, x1:x2]

        if region.size == 0:
            return ""

        # Preprocess for OCR
        processed_region = preprocess_for_ocr(region)

        # Convert to PIL Image
        pil_image = Image.fromarray(processed_region)

        # Simple OCR configuration
        custom_config = r'--oem 3 --psm 6'

        # Extract text
        text = pytesseract.image_to_string(pil_image, config=custom_config)

        # Clean up the text
        text = text.strip()
        text = ' '.join(text.split())  # Remove extra whitespace

        return text

    except Exception as e:
        print(f"❌ OCR Error: {e}")
        return ""

def process_medical_form(image_path, model_path, conf_threshold=0.5):
    """Process a medical form and extract all field values"""
    print(f"🏥 Processing: {image_path}")

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        return None

    # Load model
    model = YOLO(model_path)

    # Run detection
    results = model(image, conf=conf_threshold, verbose=False)

    if len(results) == 0 or len(results[0].boxes) == 0:
        print("❌ No detections found")
        return None

    detections = results[0]
    extracted_data = {}

    print(f"📝 Found {len(detections.boxes)} detections")

    # Process each detection
    for box, cls, conf in zip(detections.boxes.xyxy, detections.boxes.cls, detections.boxes.conf):
        class_id = int(cls)
        confidence = float(conf)
        bbox = [int(coord) for coord in box.tolist()]

        if class_id in FIELD_CLASSES:
            field_name = FIELD_CLASSES[class_id]

            # Extract text from this region
            text = extract_text_from_region(image, bbox)

            extracted_data[field_name] = text
            print(f"   {field_name}: '{text}' (conf: {confidence:.3f})")

    # Add metadata
    extracted_data["_metadata"] = {
        "source_image": str(image_path),
        "fields_detected": len(extracted_data),
        "total_fields": len(FIELD_CLASSES),
        "confidence_threshold": conf_threshold
    }

    # Transform the extracted data to the desired format
    transformed_data = transform_layout(extracted_data)

    return transformed_data

def main():
    parser = argparse.ArgumentParser(description='Simple Medical Form OCR Extraction')
    parser.add_argument('--input', required=True, help='Path to input image')
    parser.add_argument('--model', default='best.pt',
                       help='Path to trained model')
    parser.add_argument('--output', help='Path to output JSON file')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"❌ Input file not found: {args.input}")
        return

    if not os.path.exists(args.model):
        print(f"❌ Model not found: {args.model}")
        return

    print("🔬 Simple Medical Form OCR Extraction")
    print("=" * 50)
    print(f"Input: {args.input}")
    print(f"Model: {args.model}")
    print(f"Confidence: {args.conf}")

    # Process the form
    result = process_medical_form(args.input, args.model, args.conf)

    if result is None:
        print("❌ Processing failed")
        return

    # Print results
    print("\n📋 Extracted Data:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # Save to file if requested
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Saved results to: {args.output}")

    print("\n✅ Processing complete!")
    print(f"   📊 Fields extracted: {result['_metadata']['fields_detected']}/{result['_metadata']['total_fields']}")

if __name__ == "__main__":
    main()
