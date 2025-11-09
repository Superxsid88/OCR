# server_gpu.py  — Qwen2-VL-2B (GPU 4-bit) with correct <image> prompt

import os, json, re, torch
from io import BytesIO
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    BitsAndBytesConfig,
)
from validator import validate_and_fix
try:
    import pytesseract
    # ensure binary path is visible
    if not os.getenv("TESSDATA_PREFIX"):
        os.environ["PATH"] += os.pathsep + r"C:\Program Files\Tesseract-OCR"
    pytesseract.get_tesseract_version()
    _OCR_OK = True
except Exception as e:
    print("⚠️  OCR disabled:", e)
    _OCR_OK = False

# ---------- Config ----------
MODEL_ID     = os.getenv("MODEL_ID", "Qwen/Qwen2-VL-2B-Instruct")
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "1") == "1"
CUDA_DEVICE  = int(os.getenv("CUDA_DEVICE", "0"))

# Thread caps (Windows-friendly)
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
torch.set_num_threads(6)

app = FastAPI(title="Cheque VLM (GPU 4-bit)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------- Model load ----------
def load_model():
    if not torch.cuda.is_available():
        print("⚠️  CUDA GPU not available; install CUDA PyTorch and check your NVIDIA driver.")

    quant_kw = {}
    if LOAD_IN_4BIT:
        quant_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    # NOTE: accelerate expects GPU keys as integers, not "cuda:0"
    max_memory = {CUDA_DEVICE: "3.2GiB", "cpu": "14GiB"}

    print(f"Loading {MODEL_ID} (4-bit={LOAD_IN_4BIT})…")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        device_map="auto",
        max_memory=max_memory,
        dtype=torch.float16,   # (new kw; avoids deprecation warning)
        **quant_kw,
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    return model, processor

model, processor = load_model()

# ---------- Prompts ----------
SYSTEM_PROMPT = (
    "Tu es un extracteur de champs pour chèques (FR/FCFA). "
    "Analyse l'image et renvoie EXCLUSIVEMENT un JSON valide (UNE SEULE LIGNE), "
    "sans aucun texte avant/après, avec ce schéma exact : "
    '{"date":"YYYY-MM-DD","payee_name":str,"amount_numeric":float,"amount_words_fr":str,'
    '"currency":str,"cheque_number":str,"bank_name":str,"iban_or_rib":str,"city":str,'
    '"signature_present":true|false,"micr_line":str}. '
    "Ignore tout le texte superflu et garde la ponctuation JSON correcte."
)

# text-only few-shots to teach the JSON format
FEW_SHOT = [
    {
        "role": "assistant",
        "content": [
            {"type":"text","text":
             '{"date":"2025-07-24","payee_name":"Kouadio Volery","amount_numeric":23800300.0,'
             '"amount_words_fr":"deux cent trente-huit mille francs CFA","currency":"FCFA",'
             '"cheque_number":"9085152","bank_name":"Bank of Africa",'
             '"iban_or_rib":"CI0320100300528611014081","city":"Abidjan","signature_present":true,'
             '"micr_line":"9085152 3903201003814 00528611014081"}'}
        ]
    },
    {
        "role": "assistant",
        "content": [
            {"type":"text","text":
             '{"date":"2024-03-13","payee_name":"Dr. Boffola Louvray","amount_numeric":252600.0,'
             '"amount_words_fr":"deux cent cinquante-deux mille six cents francs CFA","currency":"FCFA",'
             '"cheque_number":"8890498","bank_name":"Banque Nationale d’Investissement",'
             '"iban_or_rib":"CI0920101300020120006297","city":"Abidjan","signature_present":true,'
             '"micr_line":"8890498 3909201013974 000201200062"}'}
        ]
    }
]

def build_messages():
    return [
        {"role":"system","content":[{"type":"text","text": SYSTEM_PROMPT}]},
        *FEW_SHOT,
    ]

def decode_json_only(text: str):
    # keep the last {...} block
    matches = re.findall(r"\{.*\}", text, flags=re.S)
    for cand in reversed(matches):
        try:
            return json.loads(cand)
        except Exception:
            continue
    return {}

from PIL import ImageOps, ImageFilter

def enhance_for_cheque(im: Image.Image) -> Image.Image:
    # 1) Autocontrast helps pencil/pen strokes
    im = ImageOps.autocontrast(im, cutoff=1)
    # 2) Gentle sharpen
    im = im.filter(ImageFilter.SHARPEN)
    # 3) Resize up (shorter edge ~1024) so encoder sees more detail
    w, h = im.size
    scale = 1024 / min(w, h)
    if scale > 1.0:
        im = im.resize((int(w*scale), int(h*scale)), resample=Image.Resampling.LANCZOS)
    return im
import pytesseract, re

def ocr_digits_regions(im: Image.Image):
    # very light OCR for digits only
    config = "--psm 6 -c tessedit_char_whitelist=0123456789/"
    
    txt = pytesseract.image_to_string(im, config=config) or ""
    txt = txt.strip()

    # try to find date like dd/mm/yyyy or dd-mm-yyyy
    m_date = re.search(r"\b([0-3]?\d)[/\-]([0-1]?\d)[/\-](\d{2,4})\b", txt)
    date_hint = None
    if m_date:
        d, m, y = m_date.groups()
        if len(y) == 2:
            y = "20" + y
        date_hint = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"

    # numeric amount (remove FCFA separators)
    m_amt = re.search(r"\b(\d{1,3}(?:[ .]\d{3})+|\d+)(?:[,\.]\d{2})?\b", txt)
    amount_hint = None
    if m_amt:
        amt = re.sub(r"[ .]", "", m_amt.group(0)).replace(",", ".")
        try:
            amount_hint = float(amt)
        except:
            pass

    # MICR-like long digit string:
    micr_hint = None
    m_micr = re.findall(r"\b\d{10,}\b", txt)
    if m_micr:
        micr_hint = max(m_micr, key=len)

    return date_hint, amount_hint, micr_hint

# ---------- API ----------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGB")
    img = enhance_for_cheque(img)

    # ---- optional OCR hints (auto-off if not installed) ----
    date_hint, amount_hint, micr_hint = ocr_digits_regions(img)
    hint_text = ""
    if date_hint:
        hint_text += f" Indice: la date imprimée semble être {date_hint}."
    if amount_hint is not None:
        hint_text += f" Indice: le montant en chiffres imprimés semble être {amount_hint:.2f}."
    if micr_hint:
        hint_text += f" Indice: la ligne MICR contient '{micr_hint}'."

    # ---- instruction (add hints here, BEFORE messages) ----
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

    # ---- messages (image placeholder + text) ----
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_instruction},
            ],
        }
    ]

    # Keep tokenize=False so image placeholder survives
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = processor(
        text=[prompt],
        images=[img],            # exactly one image for one placeholder
        return_tensors="pt",
    )

    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=768,
            do_sample=False,     # greedy
            temperature=0.0,
        )

    text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
    # print("\n==== RAW MODEL TEXT ====\n", text[:1000], "\n========================\n")

    raw_json = decode_json_only(text)
    result = validate_and_fix(raw_json)
    return {"result": result, "model_text": text}
