# server_mps.py — Qwen2-VL-2B on Apple Silicon (MPS/Metal), with image enhancement + optional OCR hints
import os, json, re, torch
from io import BytesIO
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, ImageFilter

from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from validator import validate_and_fix

# ------------------ Device config (MPS) ------------------
USE_MPS = torch.backends.mps.is_available()
DEVICE = torch.device("mps") if USE_MPS else torch.device("cpu")
print(f"Using device: {DEVICE}")

# Recommended for stability on MPS
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")  # kinder memory behavior

# ------------------ Model config ------------------
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2-VL-2B-Instruct")
DTYPE = torch.float16 if USE_MPS else torch.float32  # MPS prefers fp16

app = FastAPI(title="Cheque VLM (MPS)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ------------------ Optional OCR assist ------------------
try:
    import pytesseract
    # make sure brew path is visible in shells that don't inherit login PATH
    if "/opt/homebrew/bin" not in os.environ.get("PATH", ""):
        os.environ["PATH"] += os.pathsep + "/opt/homebrew/bin"
    pytesseract.get_tesseract_version()
    _OCR_OK = True
except Exception as e:
    print("⚠️  OCR assist disabled:", e)
    pytesseract = None
    _OCR_OK = False

def ocr_digits_regions(im: Image.Image):
    """
    Very light, global OCR for digits. Returns (date_hint 'YYYY-MM-DD'|None,
    amount_hint float|None, micr_hint str|None). Auto-disabled if Tesseract missing.
    """
    if not _OCR_OK:
        return None, None, None
    try:
        config = "--psm 6 -c tessedit_char_whitelist=0123456789/.-"
        txt = pytesseract.image_to_string(im, config=config) or ""
        txt = txt.strip()

        # date like 27/05/2020 or 27-05-20
        m_date = re.search(r"\b([0-3]?\d)[/\-]([0-1]?\d)[/\-](\d{2,4})\b", txt)
        date_hint = None
        if m_date:
            d, m, y = m_date.groups()
            if len(y) == 2:
                y = "20" + y
            date_hint = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"

        # numeric amount (accept 1 234 567 or 1.234.567,89 etc.)
        m_amt = re.search(r"\b(\d{1,3}(?:[ .]\d{3})+|\d+)(?:[,.]\d{2})?\b", txt)
        amount_hint = None
        if m_amt:
            amt = m_amt.group(0)
            amt = re.sub(r"[ .]", "", amt).replace(",", ".")
            try:
                amount_hint = float(amt)
            except:
                pass

        # MICR: choose the longest 10+ digits
        micr_hint = None
        m_micr_all = re.findall(r"\b\d{10,}\b", txt)
        if m_micr_all:
            micr_hint = max(m_micr_all, key=len)

        return date_hint, amount_hint, micr_hint
    except Exception:
        return None, None, None

# ------------------ Utilities ------------------
def enhance_for_cheque(im: Image.Image) -> Image.Image:
    im = ImageOps.autocontrast(im, cutoff=1)
    im = im.filter(ImageFilter.SHARPEN)
    w, h = im.size
    short = min(w, h)
    scale = 1024 / short if short > 0 else 1.0
    if scale > 1.0:
        im = im.resize((int(w * scale), int(h * scale)), resample=Image.Resampling.LANCZOS)
    return im

def decode_json_only(text: str):
    matches = re.findall(r"\{.*\}", text, flags=re.S)
    for cand in reversed(matches):
        try:
            return json.loads(cand)
        except Exception:
            continue
    return {}

# ------------------ Load model ------------------
def load_model():
    print(f"Loading {MODEL_ID} on {DEVICE} (dtype={DTYPE}) …")
    # On Mac we avoid bitsandbytes; load in fp16 (MPS) or fp32 (CPU)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        device_map="mps" if USE_MPS else "cpu",
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    return model, processor

model, processor = load_model()

# ------------------ API ------------------
@app.get("/health")
def health():
    return {"ok": True, "device": str(DEVICE)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGB")
    img = enhance_for_cheque(img)

    # OCR hints (optional)
    date_hint, amount_hint, micr_hint = ocr_digits_regions(img)
    hint_text = ""
    if date_hint:
        hint_text += f" Indice: la date imprimée semble être {date_hint}."
    if amount_hint is not None:
        hint_text += f" Indice: le montant en chiffres imprimés semble être {amount_hint:.2f}."
    if micr_hint:
        hint_text += f" Indice: la ligne MICR contient '{micr_hint}'."

    user_instruction = (
        "Analyse ce chèque (FR/FCFA). Renvoie UNIQUEMENT un JSON valide sur UNE SEULE LIGNE, "
        "sans texte avant/après, selon ce schéma EXACT : "
        '{"date":"YYYY-MM-DD","payee_name":str,"amount_numeric":float,"amount_words_fr":str,'
        '"currency":str,"cheque_number":str,"bank_name":str,"iban_or_rib":str,"city":str,'
        '"signature_present":true|false,"micr_line":str}. '
        'Règles : 1) Utilise la chaîne MICR si visible pour "cheque_number"/"micr_line". '
        '2) "currency" ∈ {"FCFA","EUR"}. 3) "date" au format YYYY-MM-DD. '
        '4) Si une valeur est introuvable, mets null.'
        + hint_text
    )

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},  # one image placeholder
            {"type": "text", "text": user_instruction},
        ],
    }]

    # IMPORTANT: tokenize=False so the image placeholder is preserved
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = processor(
        text=[prompt],
        images=[img],                 # one image for one placeholder
        return_tensors="pt",
    )

    # Move tensors to device
    inputs = {k: (v.to(DEVICE) if hasattr(v, "to") else v) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=768,
            do_sample=False,          # greedy
            temperature=0.0,
        )

    text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
    # print("\n==== RAW MODEL TEXT ====\n", text[:1000], "\n========================\n")

    raw_json = decode_json_only(text)
    result = validate_and_fix(raw_json)
    return {"result": result, "model_text": text}
