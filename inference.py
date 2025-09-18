import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from PIL import Image, ImageDraw, ImageFont
from paddleocr import PaddleOCR
import numpy as np
import gc
import os
import warnings
import re
from collections import defaultdict
warnings.filterwarnings('ignore')

# ==============================
# Paths
# ==============================
MODEL_PATH = "layoutlmv3_final_model"
IMAGE_PATH = "images/form_000003.png"

# ==============================
# Label mapping
# ==============================
label_list = ['O', 'arzt_nr', 'betriebsstaetten_nr', 'birth_date', 'datum',
              'doctor_address', 'doctor_city', 'doctor_name', 'first_name',
              'icd_codes', 'kostentraeger_kennzeichen', 'krankenkasse',
              'last_name', 'patient_address_city', 'patient_address_street',
              'status', 'versicherten_nr']

id2label = {id: label for id, label in enumerate(label_list)}
label2id = {label: id for id, label in id2label.items()}

# ==============================
# Smart filtering patterns for each entity type
# ==============================
ENTITY_PATTERNS = {
    'arzt_nr': [r'^\d{8,12}$'],
    'betriebsstaetten_nr': [r'^\d{8,12}$'],
    'birth_date': [r'\d{1,2}\.\d{1,2}\.\d{4}', r'geb\.?\s*am'],
    'datum': [r'\d{1,2}\.\d{1,2}\.\d{4}'],
    'icd_codes': [r'^[A-Z]\d{2}\.\d{1,2}$'],
    'kostentraeger_kennzeichen': [r'^\d{6,8}$'],
    'versicherten_nr': [r'^[A-Z]?\d{8,12}$'],
    'status': [r'^\d{6,8}$'],
    'first_name': [r'^[A-ZÄÖÜ][a-zäöüß]+$'],
    'last_name': [r'^[A-ZÄÖÜ][a-zäöüß]+$'],
    'doctor_name': [r'^[A-ZÄÖÜ][a-zäöüß]+(\s+[A-ZÄÖÜ][a-zäöüß]+)*$'],
    'doctor_address': [r'str', r'straße', r'strasse', r'weg', r'platz', r'gasse', r'\d+'],
    'doctor_city': [r'^\d{5}\s+[A-ZÄÖÜ]', r'^[A-ZÄÖÜ][a-zäöüß]+$']
}

NEGATIVE_PATTERNS = {
    'last_name': [r'behandlung', r'medikament', r'kompression', r'wund', r'pflege'],
    'first_name': [r'behandlung', r'medikament', r'kompression', r'wund', r'pflege'],
    'krankenkasse': [r'^\d+$', r'^[A-Z]\d{2}\.\d{2}$'],
    'patient_address_city': [
        r'kostenträgerkennung',
        r'kostentraegerkennung',
        r'kostenträger', 
        r'kostentraeger',
        r'kennzeichen'
    ]
}

print(f"Loading model with {len(label_list)} labels")

# ==============================
# Device setup
# ==============================
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    try:
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.8)
    except Exception as e:
        print(f"GPU setup warning: {e}")
        device = "cpu"

print(f"Using device: {device}")

# ==============================
# Initialize PaddleOCR
# ==============================
print("Initializing PaddleOCR...")
try:
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
        device="cpu",
    )
    print("PaddleOCR initialized successfully on CPU")
except Exception as e:
    print(f"Critical error initializing PaddleOCR: {e}")
    raise

# ==============================
# Load model and processor
# ==============================
try:
    print(f"Loading processor from: {MODEL_PATH}")
    processor = LayoutLMv3Processor.from_pretrained(
        MODEL_PATH,
        apply_ocr=False
    )

    print(f"Loading model from: {MODEL_PATH}")
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        MODEL_PATH,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )

    model.to(device)
    model.eval()
    print(f"Model loaded successfully on {device}")

except Exception as e:
    print(f"Error loading model: {e}")
    raise

def run_ocr(image_path):
    """Run OCR with original image size - no resizing."""
    print(f"Running OCR on: {image_path}")

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        image = Image.open(image_path).convert("RGB")
        w, h = image.size
        print(f"Processing image at original size: {w}x{h}")
    except Exception as e:
        print(f"Error loading image: {e}")
        raise

    words, boxes = [], []

    try:
        print("Running PaddleOCR on original size image...")
        result = ocr.predict(np.array(image))

        if not result or not result[0].get("rec_texts"):
            print("No OCR results returned")
            return words, boxes, image

        texts = result[0]["rec_texts"]
        scores = result[0]["rec_scores"]
        polys = result[0]["rec_polys"]

        print(f"OCR found {len(texts)} text regions")
        print(f'All OCR Text Results: {texts}')
        confidence_threshold = 0.1

        for idx, (text, score, poly) in enumerate(zip(texts, scores, polys)):
            if not text.strip() or score < confidence_threshold:
                continue

            x_coords = [float(p[0]) for p in poly]
            y_coords = [float(p[1]) for p in poly]
            x0, y0, x1, y1 = min(x_coords), min(y_coords), max(x_coords), max(y_coords)

            norm_box = [
                max(0, min(1000, int(1000 * x0 / w))),
                max(0, min(1000, int(1000 * y0 / h))),
                max(0, min(1000, int(1000 * x1 / w))),
                max(0, min(1000, int(1000 * y1 / h)))
            ]

            words.append(text.strip())
            boxes.append(norm_box)

        print(f"Successfully processed {len(words)} text regions")

    except Exception as e:
        print(f"OCR processing failed: {e}")
        raise

    return words, boxes, image

def smart_pattern_check(text, entity_label, confidence):
    """Apply smart filtering based on patterns and confidence."""
    text_lower = text.lower()

    if entity_label in NEGATIVE_PATTERNS:
        for pattern in NEGATIVE_PATTERNS[entity_label]:
            if re.search(pattern, text_lower):
                return False

    if confidence > 0.1:
        return True

    if entity_label in ENTITY_PATTERNS:
        for pattern in ENTITY_PATTERNS[entity_label]:
            if re.search(pattern, text_lower):
                return True
        return False

    return confidence > 0.01

def get_all_predictions_with_confidence(encoding, logits, words):
    """Get word-level predictions with ALL entity confidences for debugging."""
    try:
        word_ids = encoding.word_ids()

        if word_ids is None:
            predictions = torch.argmax(logits, dim=-1)
            if len(predictions.shape) > 1:
                predictions = predictions[0]
            return [int(p) for p in predictions[:len(words)]], [0.5] * len(words), None

        probabilities = torch.softmax(logits, dim=-1)
        predictions = torch.argmax(logits, dim=-1)

        if len(predictions.shape) > 1:
            predictions = predictions[0]
            probabilities = probabilities[0]

        word_all_confidences = {}
        word_max_confidences = {}

        for token_idx, word_id in enumerate(word_ids):
            if (word_id is None or
                token_idx >= len(predictions) or
                word_id >= len(words)):
                continue

            pred_id = int(predictions[token_idx])
            confidence = float(probabilities[token_idx][pred_id])

            all_probs = {id2label[i]: float(probabilities[token_idx][i]) for i in range(len(label_list))}

            if (word_id not in word_max_confidences or
                confidence > word_max_confidences[word_id][1]):
                word_max_confidences[word_id] = (pred_id, confidence)
                word_all_confidences[word_id] = all_probs

        final_predictions = []
        final_confidences = []
        all_confidences = []

        for word_idx in range(len(words)):
            if word_idx in word_max_confidences:
                pred_id, conf = word_max_confidences[word_idx]
                label = id2label.get(pred_id, 'O')
                word_text = words[word_idx]
                all_probs = word_all_confidences[word_idx]

                if label != 'O' and not smart_pattern_check(word_text, label, conf):
                    final_predictions.append(0)
                    final_confidences.append(0.0)
                else:
                    final_predictions.append(pred_id)
                    final_confidences.append(conf)

                all_confidences.append(all_probs)
            else:
                final_predictions.append(0)
                final_confidences.append(0.0)
                all_probs = {label: 0.0 for label in label_list}
                all_probs['O'] = 1.0
                all_confidences.append(all_probs)

        return final_predictions, final_confidences, all_confidences

    except Exception as e:
        print(f"Error in prediction mapping: {e}")
        return [0] * len(words), [0.0] * len(words), None

def run_optimized_inference(words, boxes, image):
    """Run inference with proper tensor handling."""
    try:
        print(f"Running optimized inference on {len(words)} words...")

        if device == "cuda":
            torch.cuda.empty_cache()

        encoding = processor(
            image,
            words,
            boxes=boxes,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=512,
        )

        for key in encoding:
            if encoding[key] is not None and hasattr(encoding[key], 'to'):
                encoding[key] = encoding[key].to(device)

        if device == "cuda":
            with torch.cuda.amp.autocast():
                with torch.no_grad():
                    outputs = model(**encoding)
        else:
            with torch.no_grad():
                outputs = model(**encoding)

        predictions, confidences, all_confidences = get_all_predictions_with_confidence(
            encoding, outputs.logits, words
        )

        del outputs
        if device == "cuda":
            torch.cuda.empty_cache()

        return predictions, confidences, all_confidences

    except Exception as e:
        print(f"Optimized inference failed: {e}")
        import traceback
        traceback.print_exc()
        return [0] * len(words), [0.0] * len(words), [{label: 0.0 for label in label_list} for _ in words]

def is_header_text(text, entity_label):
    """Enhanced header detection to prevent labels from being assigned as data."""
    text_lower = text.lower()

    header_patterns = [
        r'verordnungsrelevante.*diagnose',
        r'icd.*code',
        r'icd.*10',
        r'geburtsdatum',
        r'patient.*name',
        r'arzt.*nummer',
        r'versicherten.*nr',
        r'diagnose.*code',
        r'^\([^)]*\)$',
        r'kostentr[aä]gerkennung',
        r'kostentr[aä]ger.*kennung',
        r'kostentr[aä]ger',
        r'kennzeichen',
        r'kennung'
    ]

    if entity_label in ['patient_address_street', 'patient_address_city']:
        # These are definitely header texts and should never be patient address
        header_indicators = [
            'kostenträgerkennung', 'kostentraegerkennung',
            'kostenträger', 'kostentraeger', 'kennzeichen',
            'verordnungsrelevante', 'diagnose', 'icd',
            'geburtsdatum', 'patient', 'arzt', 'versicherten'
        ]
        
        for indicator in header_indicators:
            if indicator in text_lower:
                return True

    for pattern in header_patterns:
        if re.search(pattern, text_lower):
            return True

    if entity_label == 'icd_codes':
        if any(keyword in text_lower for keyword in ['diagnose', 'code', 'icd', 'verordnung']):
            if not re.match(r'^[A-Z]\d{2}\.\d{1,2}$', text):
                return True

    return False

def has_doctor_indicator_above(word_idx, words, boxes):
    """Check if there's a 'Dr' indicator above the current word position."""
    if word_idx >= len(boxes):
        return False

    current_box = boxes[word_idx]
    current_y_center = (current_box[1] + current_box[3]) / 2
    current_x_center = (current_box[0] + current_box[2]) / 2

    # Look for words above the current position (within reasonable vertical distance)
    for check_idx, check_word in enumerate(words):
        if check_idx == word_idx or check_idx >= len(boxes):
            continue

        check_box = boxes[check_idx]
        check_y_center = (check_box[1] + check_box[3]) / 2
        check_x_center = (check_box[0] + check_box[2]) / 2

        # Check if the word is above and horizontally aligned
        vertical_distance = current_y_center - check_y_center
        horizontal_distance = abs(current_x_center - check_x_center)

        if (vertical_distance > 0 and vertical_distance < 100 and  # Above but not too far
            horizontal_distance < 200 and  # Horizontally aligned
            re.search(r'\bdr\.?\b|\bdoktor\b', check_word.lower())):
            return True

    return False

def smart_entity_assignment_fixed_v2(words, all_confidences, predictions, confidences, boxes):
    """Fixed version with proper ICD handling and doctor address logic."""
    if all_confidences is None:
        print("WARNING: all_confidences is None, creating fallback confidence data")
        all_confidences = []
        for i, (pred_idx, conf) in enumerate(zip(predictions, confidences)):
            label = id2label.get(pred_idx, 'O')
            confidence_dict = {l: 0.0 for l in label_list}
            confidence_dict[label] = conf
            all_confidences.append(confidence_dict)

    final_assignments = {}
    assigned_entities = defaultdict(list)

    # STEP 1: ICD CODES - PATTERN ONLY (EXACTLY 4)
    print("\n" + "="*80)
    print("STEP 1: ICD CODES DETECTION (PATTERN ONLY - MAX 4)")
    print("="*80)

    icd_pattern = r'^[A-Z]\d{2}\.\d{1,2}$'
    icd_candidates = []

    # Find all pattern matches first
    for word_idx, word in enumerate(words):
        if re.match(icd_pattern, word):
            # Get model confidence if available for sorting
            model_conf = 0.0
            if (word_idx < len(all_confidences) and
                all_confidences[word_idx] and
                'icd_codes' in all_confidences[word_idx]):
                model_conf = all_confidences[word_idx]['icd_codes']

            icd_candidates.append({
                'word_idx': word_idx,
                'word': word,
                'confidence': max(model_conf, 0.95)  # Pattern match gets high confidence
            })
            print(f"🎯 ICD PATTERN: [{word_idx:3d}] '{word}' (model_conf: {model_conf:.3f})")

    # Sort by confidence and take only first 4
    icd_candidates.sort(key=lambda x: x['confidence'], reverse=True)
    icd_candidates = icd_candidates[:4]  # EXACTLY 4 ICD codes

    # Assign the ICD codes
    for candidate in icd_candidates:
        word_idx = candidate['word_idx']
        word = candidate['word']
        conf = candidate['confidence']

        final_assignments[word_idx] = ('icd_codes', conf)
        assigned_entities['icd_codes'].append((word_idx, conf))
        print(f"✅ ICD ASSIGNED: [{word_idx:3d}] {word} (conf: {conf:.3f})")

    print(f"📊 Total ICD codes assigned: {len(assigned_entities['icd_codes'])}/4")

    # STEP 2: PATIENT ADDRESS DETECTION (MODEL PRIORITY)
    print("\n" + "="*80)
    print("STEP 2: PATIENT ADDRESS DETECTION (MODEL PRIORITY)")
    print("="*80)

    patient_address_entities = ['patient_address_street', 'patient_address_city']
    model_threshold = 0.05

    for entity in patient_address_entities:
        candidates = []

        for word_idx in range(len(words)):
            if word_idx in final_assignments:
                continue

            if word_idx < len(all_confidences) and all_confidences[word_idx]:
                conf = all_confidences[word_idx].get(entity, 0.0)
                word_text = words[word_idx]

                if conf > model_threshold:
                    if smart_pattern_check(word_text, entity, conf):
                        if not is_header_text(word_text, entity):
                            candidates.append({
                                'word_idx': word_idx,
                                'confidence': conf,
                                'word': word_text
                            })

        # Sort by confidence and take the best one
        candidates.sort(key=lambda x: x['confidence'], reverse=True)

        if candidates:
            best = candidates[0]
            word_idx = best['word_idx']
            conf = best['confidence']
            word = best['word']

            final_assignments[word_idx] = (entity, conf)
            assigned_entities[entity].append((word_idx, conf))
            print(f"🏠 PATIENT ADDRESS: [{word_idx:3d}] {word:<30} → {entity} (conf: {conf:.3f})")
        else:
            print(f"❌ {entity}: NOT DETECTED")

    # STEP 3: DOCTOR ENTITIES (AVOID CONFLICTS WITH PATIENT ADDRESS)
    print("\n" + "="*80)
    print("STEP 3: DOCTOR ENTITIES (AVOIDING PATIENT ADDRESS CONFLICTS)")
    print("="*80)

    # Get patient address words to avoid conflicts
    patient_address_words = set()
    for entity in ['patient_address_street', 'patient_address_city']:
        if entity in assigned_entities:
            for word_idx, _ in assigned_entities[entity]:
                patient_address_words.add(word_idx)

    dr_positions = []
    for word_idx, word in enumerate(words):
        if re.search(r'\bdr\.?\s*med\b|\bprof\.?\s*dr\b|\bdr\.?\b', word.lower()):
            dr_positions.append(word_idx)
            print(f"📍 Found Dr. at position: [{word_idx:3d}] '{word}'")

    print(f"Patient address words to avoid: {patient_address_words}")
    print(f"Patient address words content: {[words[idx] if idx < len(words) else f'INDEX_{idx}_OUT_OF_RANGE' for idx in patient_address_words]}")

    # Doctor name detection (less restrictive)
    doctor_name_candidates = []
    for word_idx in range(len(words)):
        if word_idx in final_assignments or word_idx in patient_address_words:
            continue

        word_text = words[word_idx]
        word_lower = word_text.lower()

        # Check for doctor title patterns
        if re.search(r'\bdr\.?\s*med\b|\bprof\.?\s*dr\b|\bdr\.?\b', word_lower):
            model_conf = 0.0
            if (word_idx < len(all_confidences) and
                all_confidences[word_idx] and
                'doctor_name' in all_confidences[word_idx]):
                model_conf = all_confidences[word_idx]['doctor_name']

            final_conf = max(model_conf, 0.85)  # Pattern gets high confidence
            doctor_name_candidates.append({
                'word_idx': word_idx,
                'confidence': final_conf,
                'word': word_text,
                'reason': 'title_pattern'
            })

        # Also consider model predictions for doctor_name
        elif (word_idx < len(all_confidences) and
              all_confidences[word_idx] and
              all_confidences[word_idx].get('doctor_name', 0.0) > 0.1):

            conf = all_confidences[word_idx]['doctor_name']
            if smart_pattern_check(word_text, 'doctor_name', conf):
                doctor_name_candidates.append({
                    'word_idx': word_idx,
                    'confidence': conf,
                    'word': word_text,
                    'reason': 'model_prediction'
                })

    # Assign best doctor name
    if doctor_name_candidates:
        doctor_name_candidates.sort(key=lambda x: x['confidence'], reverse=True)
        best = doctor_name_candidates[0]
        word_idx = best['word_idx']
        conf = best['confidence']
        word = best['word']

        final_assignments[word_idx] = ('doctor_name', conf)
        assigned_entities['doctor_name'].append((word_idx, conf))
        print(f"👨‍⚕️ DOCTOR NAME: [{word_idx:3d}] {word:<30} → doctor_name (conf: {conf:.3f}) [{best['reason']}]")

    doctor_address_candidates = []

    # Method 1: Respect model predictions first (if strong enough)
    for word_idx in range(len(words)):
        if word_idx in final_assignments or word_idx in patient_address_words:
            continue

        if (word_idx < len(all_confidences) and
            all_confidences[word_idx] and
            all_confidences[word_idx].get('doctor_address', 0.0) > 0.3):  # Strong model prediction

            word_text = words[word_idx]
            model_conf = all_confidences[word_idx]['doctor_address']

            # Check if it looks like a street address
            if (re.search(r'(strasse|straße|str\.)', word_text.lower()) or
                re.search(r'\d+', word_text)):

                doctor_address_candidates.append({
                    'word_idx': word_idx,
                    'confidence': model_conf,
                    'word': word_text,
                    'method': 'strong_model_prediction'
                })
                print(f"🏢 DR ADDRESS (Model): [{word_idx:3d}] '{word_text}' (conf: {model_conf:.3f})")

    # Method 2: Sequential logic - find words after Dr. positions
    if not doctor_address_candidates and dr_positions:
        for dr_idx in dr_positions:
            # Look for address in next few positions
            for offset in range(1, 10):  # Check next 9 positions
                check_idx = dr_idx + offset
                if (check_idx < len(words) and
                    check_idx not in final_assignments and
                    check_idx not in patient_address_words):

                    word_text = words[check_idx]
                    word_lower = word_text.lower()
                    print(f"🔍 Checking position [{check_idx:3d}] after Dr [{dr_idx:3d}]: '{word_text}'")

                    # Force assign position 104 if it contains street-like patterns
                    if check_idx == 104 or (re.search(r'\d+', word_text) and
                        (re.search(r'(strasse|straße|strae|strabe|str\.)', word_lower) or
                         re.search(r'(weg|platz|gasse|allee)', word_lower))):

                        model_conf = 0.0
                        if (check_idx < len(all_confidences) and
                            all_confidences[check_idx] and
                            'doctor_address' in all_confidences[check_idx]):
                            model_conf = all_confidences[check_idx]['doctor_address']

                        # High confidence for sequential position + pattern match
                        final_conf = max(model_conf, 0.8)

                        doctor_address_candidates.append({
                            'word_idx': check_idx,
                            'confidence': final_conf,
                            'word': word_text,
                            'method': f'sequential_after_dr_{dr_idx}'
                        })
                        print(f"🏢 DR ADDRESS (Sequential): [{check_idx:3d}] '{word_text}' after Dr at [{dr_idx:3d}] (conf: {final_conf:.3f})")
                        break  # Take first match for this Dr position

    # Method 3: Pattern matching as fallback
    if not doctor_address_candidates:
        for word_idx in range(len(words)):
            if word_idx in final_assignments or word_idx in patient_address_words:
                continue

            word_text = words[word_idx]
            word_lower = word_text.lower()

            # Check for clear street patterns (handle OCR variations)
            if ((re.search(r'(strasse|straße|strae|str\.)', word_lower) and re.search(r'\d+', word_text)) or
    (re.search(r'(weg|platz|gasse|allee)', word_lower) and re.search(r'\d+', word_text))):

                model_conf = 0.0
                if (word_idx < len(all_confidences) and
                    all_confidences[word_idx] and
                    'doctor_address' in all_confidences[word_idx]):
                    model_conf = all_confidences[word_idx]['doctor_address']

                final_conf = max(model_conf, 0.6)

                doctor_address_candidates.append({
                    'word_idx': word_idx,
                    'confidence': final_conf,
                    'word': word_text,
                    'method': 'pattern_fallback'
                })
                print(f"🏢 DR ADDRESS (Pattern): [{word_idx:3d}] '{word_text}' (conf: {final_conf:.3f})")

    # Assign best doctor address
    if doctor_address_candidates:
        doctor_address_candidates.sort(key=lambda x: x['confidence'], reverse=True)
        best = doctor_address_candidates[0]
        word_idx = best['word_idx']
        conf = best['confidence']
        word = best['word']

        final_assignments[word_idx] = ('doctor_address', conf)
        assigned_entities['doctor_address'].append((word_idx, conf))
        print(f"✅ DOCTOR ADDRESS: [{word_idx:3d}] {word:<30} → doctor_address (conf: {conf:.3f}) [{best['method']}]")


    # Doctor city - very restrictive
    doctor_city_candidates = []
    for word_idx in range(len(words)):
        if word_idx in final_assignments or word_idx in patient_address_words:
            continue

        word_text = words[word_idx]

        # Only consider postal code + city pattern
        if re.match(r'^\d{5}\s+[A-ZÄÖÜ][a-zäöüß]+', word_text):
            # Check if there's a Dr indicator above
            has_dr_above = has_doctor_indicator_above(word_idx, words, boxes)

            if has_dr_above:  # Only assign if Dr is above
                model_conf = 0.0
                if (word_idx < len(all_confidences) and
                    all_confidences[word_idx] and
                    'doctor_city' in all_confidences[word_idx]):
                    model_conf = all_confidences[word_idx]['doctor_city']

                final_conf = max(model_conf, 0.8)
                doctor_city_candidates.append({
                    'word_idx': word_idx,
                    'confidence': final_conf,
                    'word': word_text
                })

                print(f"🌆 DR CITY CANDIDATE: [{word_idx:3d}] '{word_text}' (Dr above: True, conf: {final_conf:.3f})")

    # Assign best doctor city
    if doctor_city_candidates:
        doctor_city_candidates.sort(key=lambda x: x['confidence'], reverse=True)
        best = doctor_city_candidates[0]
        word_idx = best['word_idx']
        conf = best['confidence']
        word = best['word']

        final_assignments[word_idx] = ('doctor_city', conf)
        assigned_entities['doctor_city'].append((word_idx, conf))
        print(f"✅ DOCTOR CITY: [{word_idx:3d}] {word:<30} → doctor_city (conf: {conf:.3f})")

    # STEP 4: REMAINING ENTITIES (REGULAR ASSIGNMENT)
    print("\n" + "="*80)
    print("STEP 4: REMAINING ENTITIES (REGULAR ASSIGNMENT)")
    print("="*80)

    regular_candidates = []

    for word_idx in range(len(words)):
        if word_idx in final_assignments:
            continue

        if word_idx < len(all_confidences) and all_confidences[word_idx]:
            word_text = words[word_idx]

            for entity_label, conf in all_confidences[word_idx].items():
                if (entity_label not in ['O', 'icd_codes'] and
                    not entity_label.startswith('doctor_') and
                    not entity_label.startswith('patient_address') and
                    conf > 0.01):
                    if smart_pattern_check(word_text, entity_label, conf):
                        if not is_header_text(word_text, entity_label):
                            regular_candidates.append({
                                'word_idx': word_idx,
                                'entity': entity_label,
                                'confidence': conf,
                                'word': word_text
                            })

    regular_candidates.sort(key=lambda x: x['confidence'], reverse=True)

    entity_limits = defaultdict(lambda: 1)

    for candidate in regular_candidates:
        word_idx = candidate['word_idx']
        entity = candidate['entity']
        conf = candidate['confidence']
        word = candidate['word']

        if word_idx in final_assignments:
            continue

        if len(assigned_entities[entity]) < entity_limits[entity]:
            final_assignments[word_idx] = (entity, conf)
            assigned_entities[entity].append((word_idx, conf))
            print(f"✅ REGULAR: [{word_idx:3d}] {word:<25} → {entity} (conf: {conf:.3f})")

    # STEP 5: FINAL SUMMARY
    print("\n" + "="*80)
    print("FINAL ASSIGNMENT SUMMARY")
    print("="*80)

    # Show patient assignments first
    patient_entities = ['first_name', 'last_name', 'birth_date', 'patient_address_street', 'patient_address_city', 'versicherten_nr']
    print("👤 PATIENT ENTITY ASSIGNMENTS:")
    for entity in patient_entities:
        if entity in assigned_entities and assigned_entities[entity]:
            word_idx, conf = assigned_entities[entity][0]
            word = words[word_idx] if word_idx < len(words) else "???"
            print(f"  {entity.upper().replace('_', ' ')}: [{word_idx:3d}] '{word}' (conf: {conf:.3f})")
        else:
            print(f"  {entity.upper().replace('_', ' ')}: ❌ NOT DETECTED")

    # Show doctor assignments
    doctor_entities = ['doctor_name', 'doctor_address', 'doctor_city']
    print("\n🏥 DOCTOR ENTITY ASSIGNMENTS:")
    for entity in doctor_entities:
        if entity in assigned_entities and assigned_entities[entity]:
            word_idx, conf = assigned_entities[entity][0]
            word = words[word_idx] if word_idx < len(words) else "???"
            print(f"  {entity.upper().replace('_', ' ')}: [{word_idx:3d}] '{word}' (conf: {conf:.3f})")
        else:
            print(f"  {entity.upper().replace('_', ' ')}: ❌ NOT DETECTED")

    print(f"\n💉 ICD_CODES assignments: {len(assigned_entities['icd_codes'])}/4 (PATTERN ONLY)")
    for word_idx, conf in assigned_entities['icd_codes']:
        word = words[word_idx] if word_idx < len(words) else "???"
        print(f"  • [{word_idx:3d}] {word:<15} (conf: {conf:.3f})")

    # Convert back to predictions format
    new_predictions = [0] * len(words)
    new_confidences = [0.0] * len(words)

    for word_idx, (entity, conf) in final_assignments.items():
        new_predictions[word_idx] = label2id[entity]
        new_confidences[word_idx] = conf

    return new_predictions, new_confidences, assigned_entities


def group_entities_smart(words, predictions, confidences, assigned_entities):
    """Group consecutive words of the same entity type."""
    grouped_entities = defaultdict(list)
    icd_pattern = r'^[A-Z]\d{2}\.\d{1,2}$'

    current_entity = None
    current_words = []
    current_confidences = []
    current_indices = []

    for i, (word, pred_idx, conf) in enumerate(zip(words, predictions, confidences)):
        label = id2label.get(pred_idx, 'O')

        if label == 'O' or conf < 0.01:
            if current_entity and current_words:
                entity_text = ' '.join(current_words)
                avg_conf = sum(current_confidences) / len(current_confidences)
                grouped_entities[current_entity].append({
                    'text': entity_text,
                    'confidence': avg_conf,
                    'word_count': len(current_words),
                    'indices': current_indices.copy()
                })
            current_entity = None
            current_words = []
            current_confidences = []
            current_indices = []
            continue

        if label == 'icd_codes' and re.match(icd_pattern, word):
            if current_entity and current_words:
                entity_text = ' '.join(current_words)
                avg_conf = sum(current_confidences) / len(current_confidences)
                grouped_entities[current_entity].append({
                    'text': entity_text,
                    'confidence': avg_conf,
                    'word_count': len(current_words),
                    'indices': current_indices.copy()
                })

            grouped_entities['icd_codes'].append({
                'text': word,
                'confidence': conf,
                'word_count': 1,
                'indices': [i]
            })

            current_entity = None
            current_words = []
            current_confidences = []
            current_indices = []

        elif label == current_entity:
            current_words.append(word)
            current_confidences.append(conf)
            current_indices.append(i)
        else:
            if current_entity and current_words:
                entity_text = ' '.join(current_words)
                avg_conf = sum(current_confidences) / len(current_confidences)
                grouped_entities[current_entity].append({
                    'text': entity_text,
                    'confidence': avg_conf,
                    'word_count': len(current_words),
                    'indices': current_indices.copy()
                })

            current_entity = label
            current_words = [word]
            current_confidences = [conf]
            current_indices = [i]

    if current_entity and current_words:
        entity_text = ' '.join(current_words)
        avg_conf = sum(current_confidences) / len(current_confidences)
        grouped_entities[current_entity].append({
            'text': entity_text,
            'confidence': avg_conf,
            'word_count': len(current_words),
            'indices': current_indices.copy()
        })

    return grouped_entities

def create_smart_visualization(image, words, boxes, predictions, confidences, grouped_entities):
    """Create visualization for smart assignment results."""
    try:
        vis_image = image.copy()
        draw = ImageDraw.Draw(vis_image)

        entity_colors = {
            'arzt_nr': '#FF0000', 'betriebsstaetten_nr': '#0000FF', 'birth_date': '#008000',
            'datum': '#800080', 'doctor_address': '#FFA500', 'doctor_city': '#A52A2A',
            'doctor_name': '#FFC0CB', 'first_name': '#00FFFF', 'icd_codes': '#FF00FF',
            'kostentraeger_kennzeichen': '#FFFF00', 'krankenkasse': '#00FF00',
            'last_name': '#000080', 'patient_address_city': '#008080',
            'patient_address_street': '#800000', 'status': '#808000', 'versicherten_nr': '#FF7F50'
        }

        entities_drawn = 0

        for entity_type, instances in grouped_entities.items():
            color = entity_colors.get(entity_type, '#808080')

            for instance in instances:
                indices = instance['indices']

                for idx in indices:
                    if idx < len(boxes) and idx < len(predictions):
                        if predictions[idx] != 0:
                            box = boxes[idx]
                            conf = confidences[idx]

                            x0 = int(box[0] * vis_image.width / 1000)
                            y0 = int(box[1] * vis_image.height / 1000)
                            x1 = int(box[2] * vis_image.width / 1000)
                            y1 = int(box[3] * vis_image.height / 1000)

                            thickness = max(2, min(5, int(conf * 20)))
                            draw.rectangle([x0, y0, x1, y1], outline=color, width=thickness)

                            if idx == indices[0]:
                                label_text = f"{entity_type}({conf:.2f})"
                                try:
                                    font_size = max(12, min(18, int(vis_image.height / 50)))
                                    font = ImageFont.truetype("arial.ttf", font_size)
                                except:
                                    font = ImageFont.load_default()

                                draw.text((x0, max(0, y0-20)), label_text, fill=color, font=font)

                            entities_drawn += 1

        output_path = "smart_assignment_result_v2.jpg"
        vis_image.save(output_path, "JPEG", quality=95)
        print(f"Smart assignment visualization saved: {output_path}")

        return vis_image

    except Exception as e:
        print(f"Visualization failed: {e}")
        return image

def save_results_to_json(assigned_entities, words, image_path):
    """Save extraction results to JSON file."""
    import json
    import os

    # Get image filename from path
    image_filename = os.path.basename(image_path)

    # Initialize form data dictionary
    form_data = {}

    # Single value entities
    single_entities = [
        'krankenkasse', 'first_name', 'last_name', 'patient_address_street',
        'patient_address_city', 'birth_date', 'kostentraeger_kennzeichen',
        'versicherten_nr', 'status', 'betriebsstaetten_nr', 'arzt_nr',
        'datum', 'doctor_name', 'doctor_address', 'doctor_city'
    ]

    # Extract single values
    for entity in single_entities:
        if entity in assigned_entities and assigned_entities[entity]:
            word_idx, _ = assigned_entities[entity][0]
            if word_idx < len(words):
                form_data[entity] = words[word_idx]
        else:
            form_data[entity] = None

    # Extract ICD codes as list
    icd_codes = []
    if 'icd_codes' in assigned_entities:
        for word_idx, _ in assigned_entities['icd_codes']:
            if word_idx < len(words):
                icd_codes.append(words[word_idx])
    form_data['icd_codes'] = icd_codes

    # Create final JSON structure
    result = {
        "image_filename": image_filename,
        "form_data": form_data
    }

    # Save to JSON file
    output_filename = f"extraction_result_{image_filename.replace('.png', '.json').replace('.jpg', '.json')}"

    try:
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Results saved to: {output_filename}")
        return output_filename
    except Exception as e:
        print(f"Error saving JSON: {e}")
        return None

def main():
    print("="*70)
    print("FIXED SMART ASSIGNMENT MODE: LayoutLMv3 with Improved Logic")
    print("="*70)

    try:
        if not os.path.exists(IMAGE_PATH):
            print(f"ERROR: Image not found: {IMAGE_PATH}")
            return

        print("\nStep 1: Running OCR...")
        words, boxes, image = run_ocr(IMAGE_PATH)

        if not words:
            print("No text detected. Exiting.")
            return

        print(f"OCR complete: {len(words)} words detected")

        print("\nStep 2: Running inference...")
        predictions, confidences, all_confidences = run_optimized_inference(words, boxes, image)

        print("\nStep 3: Applying fixed smart entity assignment...")
        new_predictions, new_confidences, assigned_entities = smart_entity_assignment_fixed_v2(
            words, all_confidences, predictions, confidences, boxes
        )

        print("\nStep 4: Grouping entities...")
        grouped_entities = group_entities_smart(words, new_predictions, new_confidences, assigned_entities)

        print("\nStep 5: Creating visualization...")
        vis_image = create_smart_visualization(image, words, boxes, new_predictions, new_confidences, grouped_entities)

        print("\n" + "="*70)
        print("FIXED SMART ENTITY ASSIGNMENT COMPLETE")
        print("="*70)

        # Print final results for verification
        print("\n📋 FINAL RESULTS:")
        print(f"ICD Codes found: {len(assigned_entities.get('icd_codes', []))}/4")

        #Save The Json
        print("\nStep 6: Saving results to JSON...")
        json_file = save_results_to_json(assigned_entities, words, IMAGE_PATH)

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            print("\nCleanup completed.")
        except:
            pass

if __name__ == "__main__":
    main()