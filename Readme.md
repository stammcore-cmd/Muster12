# Medical Form Information Extraction with LayoutLMv3

This project demonstrates how to fine-tune a LayoutLMv3 model for extracting structured information from scanned medical forms. The goal is to accurately identify and extract key entities such as patient information, doctor details, and medical codes from the document images.

## Project Description

Medical forms are often semi-structured or unstructured documents that contain vital information. Extracting this information manually is time-consuming and error-prone. This project leverages the power of LayoutLMv3, a multimodal transformer model that understands both text and layout information, to automate this extraction process.

The project involves:

1. **Data Preparation:** Annotating medical form images with bounding boxes and labels for the information to be extracted using Label Studio.
2. **Model Fine-tuning:** Fine-tuning a pre-trained LayoutLMv3 model on the annotated dataset.
3. **Inference:** Using the fine-tuned model to extract information from new medical form images.

## Entity Types

The model is trained to extract the following 16 entity types from medical forms:

Entity; Example
arzt_nr; 123456789
betriebsstaetten_nr; 987654321
birth_date; 15.03.1985
datum; 12.09.2024
doctor_address; Musterstraße 123
doctor_city; 12345 Berlin
doctor_name; Dr. med. Müller
first_name; Max
icd_codes; M54.5
kostentraeger_kennzeichen; 123456
krankenkasse; AOK Rheinland
last_name; Mustermann
patient_address_city; 54321 Hamburg
patient_address_street; Beispielweg 456
status; 123456
versicherten_nr; A123456789

## Setup

To set up the project environment, you need to install the necessary libraries:

```bash
pip install -r requirements.txt
```

**Hardware Requirements:**

- GPU recommended for training and faster inference (minimum 8GB VRAM)
- CPU inference is supported but slower
- Training on small datasets possible on CPU

## Data Labeling with Label Studio

The training data for this project was created using [Label Studio](https://labelstud.io/), an open-source data labeling tool.

### Labeling Process

1. **Project Setup***:* Create a new project in Label Studio.
2. **Data Import:** Import your medical form image's json(obtained by running paddleocr on the dataset) into the project.
3. **Labeling Interface***:* Configure the labeling interface to support image annotation with bounding boxes. Define custom labels corresponding to the information you want to extract.
4. **Annotation:** For each image, draw bounding boxes around the relevant text regions and assign the appropriate label. Ensure accurate and consistent labeling across the dataset.
5. **Export***:* Once labeling is complete, export the annotations in the "JSON-MIN" format.

### Data Format

The exported JSON file from Label Studio contains a list of dictionaries, where each dictionary represents an annotated image:

```json
[
  {
    "image": "http://localhost:8081/form_000001.png",
    "id": 101,
    "bbox": [
      {
        "x": 10.5,
        "y": 5.2,
        "width": 12.0,
        "height": 1.3,
        "rotation": 0,
        "original_width": 1241,
        "original_height": 1754
      },
      {
        "x": 25.1,
        "y": 15.7,
        "width": 10.5,
        "height": 1.2,
        "rotation": 0,
        "original_width": 1241,
        "original_height": 1754
      }
    ],
    "label": [
      {
        "x": 10.5,
        "y": 5.2,
        "width": 12.0,
        "height": 1.3,
        "rotation": 0,
        "labels": ["krankenkasse"],
        "original_width": 1241,
        "original_height": 1754
      },
      {
        "x": 25.1,
        "y": 15.7,
        "width": 10.5,
        "height": 1.2,
        "rotation": 0,
        "labels": ["birth_date"],
        "original_width": 1241,
        "original_height": 1754
      }
      // Example of more labels you could include:
      // {
      //   "x": 12.0,
      //   "y": 20.5,
      //   "width": 8.0,
      //   "height": 1.2,
      //   "rotation": 0,
      //   "labels": ["arzt_nr"],
      //   "original_width": 1241,
      //   "original_height": 1754
      // },
      // {
      //   "x": 30.0,
      //   "y": 25.5,
      //   "width": 9.0,
      //   "height": 1.1,
      //   "rotation": 0,
      //   "labels": ["doctor_name"],
      //   "original_width": 1241,
      //   "original_height": 1754
      // }
    ],
    "transcription": [
      "AOK Rheinland",
      "15.03.1985"
    ],
    "annotator": 1,
    "annotation_id": 600,
    "created_at": "2025-09-12T18:30:00Z",
    "updated_at": "2025-09-12T18:30:00Z",
    "lead_time": 120.5
  }
]

```

## Model Training

### Training Process

The training process involves several key steps:

1. **Data Loading:** Parse the Label Studio JSON annotations and load corresponding images
2. **Preprocessing:** Convert bounding boxes to LayoutLMv3 format (0-1000 coordinate system)
3. **Tokenization:** Use LayoutLMv3Processor to prepare inputs with text, images, and bounding boxes
4. **Fine-tuning:** Train the model using token classification objective

### Key Training Parameters

```python
# Model configuration
model_name = "microsoft/layoutlmv3-base"
num_labels = 17  # 16 entities + 'O' (outside)
max_length = 512
learning_rate = 1e-6
batch_size = 8  # Adjust based on GPU memory
num_epochs = 10
```

### Training Script Usage

*Note: Please provide your training code to complete this section with specific implementation details.*

## Inference

### Advanced Inference Pipeline

The inference system includes several sophisticated components:

#### 1. Smart Entity Assignment

The inference pipeline uses a multi-step approach for entity assignment:

- **Pattern-based ICD Detection:** Identifies exactly 4 ICD codes using regex patterns (`^[A-Z]\d{2}\.\d{1,2}$`)
- **Model-driven Address Detection:** Prioritizes model predictions for patient address entities
- **Conflict Resolution:** Prevents doctor and patient address conflicts through spatial analysis
- **Sequential Logic:** Uses positional relationships (e.g., addresses following doctor names)

#### 2. Entity-Specific Patterns

The system uses tailored patterns for each entity type:

```python
ENTITY_PATTERNS = {
    'arzt_nr': [r'^\d{8,12}$'],
    'birth_date': [r'\d{1,2}\.\d{1,2}\.\d{4}', r'geb\.?\s*am'],
    'icd_codes': [r'^[A-Z]\d{2}\.\d{1,2}$'],
    'doctor_address': [r'str', r'straße', r'strasse', r'weg', r'platz'],
    # ... more patterns
}
```

#### 3. Header Detection

Prevents incorrect assignments by identifying form headers:

```python
def is_header_text(text, entity_label):
    header_patterns = [
        r'verordnungsrelevante.*diagnose',
        r'icd.*code',
        r'geburtsdatum',
        r'patient.*name',
        # ... more patterns
    ]
```

### Running Inference

#### Basic Usage

```python
# Update paths
MODEL_PATH = "layoutlmv3_final_model"
IMAGE_PATH = "images/form_000000.png"  


# Run inference
python inference.py
```

#### Configuration Options

```python
# Device settings
device = "cuda" if torch.cuda.is_available() else "cpu"

# OCR settings
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    lang="en",
    device="cpu"
)

# Confidence thresholds
model_threshold = 0.05 
confidence_threshold = 0.1

<!-- 
The model threshold is intentionally set very low (0.05) to ensure predictions 
are generated for every instance. However, during post-processing, only the 
prediction with the highest probability is retained. 
-->

```

### Output Formats

#### JSON Output

The system generates structured JSON output:

```json
{
  "image_filename": "form_000003.png",
  "form_data": {
    "krankenkasse": "AOK",
    "first_name": "Max",
    "last_name": "Mustermann",
    "birth_date": "15.03.1985",
    "patient_address_street": "Beispielweg 456",
    "patient_address_city": "54321 Hamburg",
    "versicherten_nr": "A123456789",
    "doctor_name": "Dr. med. Müller",
    "doctor_address": "Musterstraße 123",
    "doctor_city": "12345 Berlin",
    "arzt_nr": "123456789",
    "icd_codes": ["M54.5", "G43.1", "Z51.1", "I10.0"]
  }
}
```

#### Visual Output

The system creates annotated images with:

- Color-coded bounding boxes for each entity type
- Confidence scores displayed
- Entity labels for easy verification

### Data Transformation Pipeline

After extracting raw data from medical forms, the system includes a sophisticated transformation pipeline that converts the extracted information into a structured target format suitable for integration with medical databases.

#### Transformation Functions

The transformation system includes specialized functions for data cleaning and field extraction:

```python
def clean_text(text: str) -> str:
    """Clean irrelevant characters from text fields"""
    # Remove OCR artifacts: ~, |, -, _, £, €, $, @, #, %, &, *, +, =, <, >, ?, /, \
    # Fix common OCR errors: Strae -> Straße, KéIn -> Köln
    # Normalize whitespace and remove leading/trailing special characters

def clean_icd_code(icd_code: str) -> str:
    """Clean ICD codes specifically"""
    # Remove special characters, keep only word chars and dots
    # Fix common OCR error: £ -> E

def extract_house_number(address_street: str) -> str:
    """Extract house number from patient_address_street (last number in string)"""
    # Find all numbers in the string and take the last one

def extract_postal_code(address_city: str) -> str:
    """Extract postal code from patient_address_city (first number field)"""
    # Split by space and take the first part if it's numeric

def extract_city_name(address_city: str) -> str:
    """Extract city name from patient_address_city (last part without numbers)"""
    # Split by space and take all parts except the first if it's numeric

def extract_doctor_title(doctor_name: str) -> str:
    """Extract title from doctor_name (everything before first name)"""
    # Look for common titles: Dr., Prof., Dr, Prof, Med., Med

def extract_doctor_first_name(doctor_name: str) -> str:
    """Extract first name from doctor_name"""
    # Remove title parts from the beginning, first remaining part

def extract_doctor_last_name(doctor_name: str) -> str:
    """Extract last name from doctor_name"""
    # Remove title parts from the beginning, last remaining part
```

#### Target Format Structure

The transformation converts raw extraction data into a structured format with three main sections:

```json
{
  "Select from [KostentrID]": {
    "Abkzg": "AOK",                    // First 3 letters of krankenkasse (uppercase)
    "Name1": "AOK Rheinland-Pfalz",    // Full krankenkasse name
    "KassenNr": 3808091,              // kostentraeger_kennzeichen as integer
    "IK": 103808091                   // "10" + kassennr (always 10 prefix)
  },
  "Select [KlientID]": {
    "Nachname": "Kaiser",              // last_name
    "vorname": "Petra",               // first_name
    "HausNr": "111",                 // Last number from patient_address_street
    "PLZ": "40210",                  // First number from patient_address_city
    "Ort": "Bochum",                 // City name from patient_address_city
    "VersichertenNr": "T498298579",  // versicherten_nr
    "Geburtsdatum": "15.11.1958",    // birth_date
    "PflegeInfo": "L03.11 G05.12 M62.45 E45.65"  // Up to 4 ICD codes, space-separated
  },
  "Select from [ArztID]": {
    "BetriebsstaettenNr": "557641405", // betriebsstaetten_nr
    "KassenarztNr": "165873441",      // arzt_nr
    "Nachname": "Schulz",             // Last name from doctor_name
    "vorname": "Gabriele",            // First name from doctor_name
    "Titel": "Dr. Med",               // Title from doctor_name
    "PLZ": 60311,                     // Postal code from doctor_city as integer
    "Ort": "Köln",                    // City name from doctor_city
    "Strasse": "Heidestraße 88"       // doctor_address
  }
}
```

#### Transformation Logic

The `transform_to_desired_format()` function orchestrates the entire transformation process:

1. **Data Cleaning:** Apply `clean_text()` and `clean_icd_code()` to all extracted fields
2. **ICD Code Processing:** 
   - Handle both list and single string inputs
   - Clean each ICD code individually
   - Limit to maximum 4 codes
   - Join with spaces for PflegeInfo field
3. **Field Extraction:** Use specialized extraction functions for complex fields
4. **Type Conversion:** Convert appropriate fields to integers (KassenNr, IK, PLZ)
5. **Error Handling:** Robust handling of None values and invalid data types

#### Data Quality Features

- **OCR Error Correction:** Fixes common German OCR errors (umlauts, currency symbols)
- **Type Safety:** Validates numeric fields before conversion to prevent crashes
- **Null Handling:** Gracefully handles missing or None values
- **Pattern Validation:** Ensures ICD codes match expected format before inclusion
- **Field Limiting:** Prevents data overflow (max 4 ICD codes, proper string lengths)

## Key Features

### Smart Assignment Logic

1. **ICD Code Priority:** Exactly 4 ICD codes detected using pattern matching
2. **Address Disambiguation:** Separates patient and doctor addresses using spatial and contextual clues
3. **Confidence Weighting:** Combines model confidence with pattern matching
4. **Header Filtering:** Prevents form headers from being classified as data

### Data Transformation Features

1. **Intelligent Field Extraction:** Specialized functions for complex field parsing (house numbers, postal codes, doctor titles)
2. **OCR Error Correction:** Automatic fixing of common German OCR errors and special characters
3. **Type Safety:** Robust validation and conversion of numeric fields with fallback handling
4. **Data Normalization:** Consistent formatting and cleaning across all extracted fields
5. **ICD Code Management:** Smart handling of medical codes with validation and limiting

### Performance Optimizations

1. **Memory Management:** Automatic GPU memory cleanup and optimization
2. **Batch Processing:** Efficient tensor handling for large images
3. **OCR Integration:** Seamless PaddleOCR integration with confidence filtering
4. **Error Handling:** Robust error handling and fallback mechanisms

### Quality Assurance

1. **Pattern Validation:** Entity-specific regex patterns for validation
2. **Confidence Thresholding:** Multi-level confidence checking
3. **Spatial Analysis:** Position-based entity relationships
4. **Conflict Resolution:** Prevents multiple entities from claiming the same text
5. **Data Integrity:** Comprehensive validation of transformed data structure

## Model Performance

The system is optimized for:

- **ICD Code Detection:** High accuracy using pattern matching
- **Patient Information:** High precision through conflict resolution
- **Doctor Information:** Spatial relationship analysis
- **Address Fields:** Disambiguation between patient and doctor addresses
- **Data Transformation:** Reliable conversion to structured target format with comprehensive error handling

## GUI Application

The system includes a user-friendly GUI application (`layoutlmv3_gui.py`) that provides:

### Features
- **Simple Interface:** Upload image and view transformed results
- **Clean Output:** Displays only the final structured JSON format
- **Export Functionality:** Save results to JSON files
- **Progress Tracking:** Real-time processing status updates
- **Error Handling:** User-friendly error messages and recovery

### Usage
```bash
# Run the GUI application
python layoutlmv3_gui.py

# Or use the batch file
run_layoutlmv3_gui.bat
```

The GUI simplifies the workflow by:
1. **Image Selection:** Browse and select medical form images
2. **Processing:** Automatic LayoutLMv3 inference and transformation
3. **Results Display:** Clean, formatted JSON output
4. **Export:** Save transformed data for integration

*Note: The GUI focuses on the final transformed output for optimal user experience, processing raw extraction data internally.*

## Creating Standalone Executable

The system supports creating a standalone Windows executable using PyInstaller for easy distribution without requiring Python installation.

### Prerequisites for Building Executable

1. **Virtual Environment:** Ensure you're working in the `venv_new` virtual environment
2. **Dependencies:** All required packages must be installed
3. **Model Files:** LayoutLMv3 model directory must be present
4. **PyInstaller:** Install PyInstaller in the virtual environment

### Building the Executable

#### Method 1: Automated Build Script
```bash
# Navigate to the project directory
cd "C:\Users\Musaib\OneDrive\Desktop\niko-layoutllmv3"

# Run the automated build script
python build_exe.py
```

#### Method 2: Manual PyInstaller Command
```bash
# Activate virtual environment
venv_new\Scripts\activate

# Install PyInstaller if not already installed
pip install pyinstaller

# Create the executable
pyinstaller --onefile --windowed --name="MedicalFormExtractor" layoutlmv3_gui.py
```

#### Method 3: Using Batch Scripts
```bash
# Use the provided batch script
build_final_exe.bat

# Or use PowerShell script
build.ps1
```

### Executable Configuration

The build process includes:

1. **Hidden Imports:** Automatically includes all required dependencies
2. **Data Files:** Bundles necessary model files and resources
3. **Icon:** Adds application icon for professional appearance
4. **Console Window:** Disabled for GUI applications (--windowed flag)

### Distribution Package

After building, create a distribution package:

```bash
# Run the distribution script
python create_distribution.py
```

This creates a `Distribution` folder containing:
- `MedicalFormExtractor.exe` - The standalone executable
- `layoutlmv3_final_model/` - Required model files
- `README.txt` - User instructions

### Executable Features

The standalone executable provides:

- **No Python Installation Required:** Runs independently on any Windows machine
- **All Dependencies Included:** PyInstaller bundles all required libraries
- **Model Files Included:** LayoutLMv3 model packaged with the executable
- **Professional Interface:** Clean GUI without console window
- **Error Handling:** Robust error messages for end users

### Troubleshooting Build Issues

#### Common Issues and Solutions:

1. **PyInstaller Not Found:**
   ```bash
   pip install pyinstaller
   # or
   python -m pip install pyinstaller
   ```

2. **Missing Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Model Files Missing:**
   - Ensure `layoutlmv3_final_model` directory exists
   - Check file paths in build script

4. **Memory Issues During Build:**
   - Close other applications
   - Use `--onefile` flag for single executable
   - Consider `--onedir` for directory-based distribution

### Advanced Build Options

#### Custom Spec File
Create a custom `.spec` file for advanced configuration:

```python
# medical_extractor.spec
a = Analysis(
    ['layoutlmv3_gui.py'],
    pathex=[],
    binaries=[],
    datas=[('layoutlmv3_final_model', 'layoutlmv3_final_model')],
    hiddenimports=[
        'torch',
        'transformers',
        'paddleocr',
        'PIL',
        'tkinter',
        'json',
        're',
        'os'
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='MedicalFormExtractor',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon.ico'
)
```

#### Build with Custom Icon
```bash
pyinstaller --onefile --windowed --icon=icon.ico --name="MedicalFormExtractor" layoutlmv3_gui.py
```

### Performance Considerations

- **File Size:** Executable will be large (200-500MB) due to bundled dependencies
- **Startup Time:** First launch may be slower due to unpacking
- **Memory Usage:** Similar to Python version, requires adequate RAM
- **Compatibility:** Test on target Windows versions before distribution

### Deployment Checklist

Before distributing the executable:

- [ ] Test on clean Windows machine without Python
- [ ] Verify all model files are included
- [ ] Test with various image formats
- [ ] Check error handling with invalid inputs
- [ ] Verify GUI responsiveness and usability
- [ ] Test JSON export functionality
- [ ] Create user documentation

## Complete Workflow Example

### Step-by-Step Process

1. **Image Input:** Upload a scanned medical form image
2. **OCR Processing:** PaddleOCR extracts text and bounding boxes
3. **AI Analysis:** LayoutLMv3 model identifies entities with confidence scores
4. **Smart Assignment:** Advanced logic assigns entities while avoiding conflicts
5. **Data Transformation:** Raw data is cleaned and converted to target format
6. **Output Generation:** Structured JSON ready for database integration

### Example Transformation Flow

**Input Image:** `form_000084.png`

**Raw OCR Output:**
```
Words: ["AOK", "Rheinland-Pfalz", "Dr.", "Med", "Gabriele", "Schulz", "M62.45", "G05.12", ...]
Boxes: [[x1,y1,x2,y2], [x1,y1,x2,y2], ...]
```

**LayoutLMv3 Predictions:**
```python
{
  "krankenkasse": "AOK Rheinland-Pfalz",
  "doctor_name": "Dr. Med Gabriele Schulz", 
  "icd_codes": ["M62.45", "G05.12", "L03.11", "E45.65"],
  "patient_address_street": "Stuttgarter Straße 111",
  "patient_address_city": "40210 Bochum"
}
```

**Transformation Process:**
```python
# Clean text
krankenkasse = clean_text("AOK Rheinland-Pfalz")  # "AOK Rheinland-Pfalz"

# Extract components
abkzg = krankenkasse[:3].upper()  # "AOK"
haus_nr = extract_house_number("Stuttgarter Straße 111")  # "111"
plz = extract_postal_code("40210 Bochum")  # "40210"
ort = extract_city_name("40210 Bochum")  # "Bochum"

# Process ICD codes
icd_codes = ["M62.45", "G05.12", "L03.11", "E45.65"]
clean_codes = [clean_icd_code(code) for code in icd_codes[:4]]
pflege_info = " ".join(clean_codes)  # "M62.45 G05.12 L03.11 E45.65"

# Extract doctor details
doctor_title = extract_doctor_title("Dr. Med Gabriele Schulz")  # "Dr. Med"
doctor_first = extract_doctor_first_name("Dr. Med Gabriele Schulz")  # "Gabriele"
doctor_last = extract_doctor_last_name("Dr. Med Gabriele Schulz")  # "Schulz"
```

**Final Transformed Output:**
```json
{
  "Select from [KostentrID]": {
    "Abkzg": "AOK",
    "Name1": "AOK Rheinland-Pfalz",
    "KassenNr": 3808091,
    "IK": 103808091
  },
  "Select [KlientID]": {
    "Nachname": "Kaiser",
    "vorname": "Petra", 
    "HausNr": "111",
    "PLZ": "40210",
    "Ort": "Bochum",
    "VersichertenNr": "T498298579",
    "Geburtsdatum": "15.11.1958",
    "PflegeInfo": "M62.45 G05.12 L03.11 E45.65"
  },
  "Select from [ArztID]": {
    "BetriebsstaettenNr": "557641405",
    "KassenarztNr": "165873441",
    "Nachname": "Schulz",
    "vorname": "Gabriele",
    "Titel": "Dr. Med",
    "PLZ": 60311,
    "Ort": "Köln",
    "Strasse": "Heidestraße 88"
  }
}
```

### Integration Points

The transformed data structure is designed for easy integration with:

- **Medical Databases:** Direct mapping to database schemas
- **Healthcare Systems:** Compatible with standard medical data formats
- **API Endpoints:** JSON structure ready for REST API consumption
- **Data Analytics:** Structured format for reporting and analysis

### Error Handling and Validation

The system includes comprehensive error handling:

```python
# Type safety for numeric conversions
if cleaned_data.get("kostentraeger_kennzeichen") and str(cleaned_data.get("kostentraeger_kennzeichen")).isdigit():
    kassen_nr = int(cleaned_data.get("kostentraeger_kennzeichen"))
else:
    kassen_nr = 0  # Safe fallback

# Null handling for text extraction
def extract_house_number(address_street: str) -> str:
    if not address_street or not isinstance(address_street, str):
        return ""  # Safe return for None/invalid inputs
    # ... extraction logic
```

This ensures the system remains robust even with incomplete or corrupted input data.
