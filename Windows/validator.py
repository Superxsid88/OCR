
import re, json
from dateutil import parser
from text_to_num import text2num

MONTHS = {"janvier":1,"février":2,"fevrier":2,"mars":3,"avril":4,"mai":5,"juin":6,
          "juillet":7,"août":8,"aout":8,"septembre":9,"octobre":10,"novembre":11,"décembre":12,"decembre":12}

SCHEMA_KEYS = ["date","payee_name","amount_numeric","amount_words_fr","currency",
               "cheque_number","bank_name","iban_or_rib","city","signature_present","micr_line"]

def iban_valid(iban: str) -> bool:
    if not iban: return False
    s = (iban[4:] + iban[:4]).upper().replace(' ','')
    num = ''.join(str(ord(c)-55) if c.isalpha() else c for c in s)
    try: return int(num) % 97 == 1
    except: return False

def normalize_date(s: str):
    if not s: return None
    s = s.strip()
    m = re.search(r'(\d{1,2})\s+([A-Za-zéûôîàèù]+)\s+(\d{4})', s, flags=re.I)
    if m:
        d, mn, y = m.groups()
        mo = MONTHS.get(mn.lower())
        if mo: return f"{int(y):04d}-{mo:02d}-{int(d):02d}"
    try:
        dt = parser.parse(s, dayfirst=True, fuzzy=True)
        return dt.strftime("%Y-%m-%d")
    except: return None

def parse_words_amount_fr(phrase: str):
    if not phrase: return None
    clean = re.sub(r'euros?|€', ' ', phrase, flags=re.I)
    clean = re.sub(r'[^A-Za-zàâäéèêëîïôöùûüç\- \']', ' ', clean)
    clean = re.sub(r'\s+', ' ', clean).strip()
    euros = None; cents = 0
    try:
        euros = text2num(clean, lang='fr')
    except: pass
    m = re.search(r'(\w+)\s+centimes?', phrase, flags=re.I)
    if m:
        try: cents = text2num(m.group(1), lang='fr')
        except: pass
    if euros is None and cents == 0: return None
    return round(float(euros or 0) + cents/100.0, 2)

def validate_and_fix(d: dict):
    for k in SCHEMA_KEYS:
        d.setdefault(k, None)

    d["date"] = normalize_date(d.get("date") or "")

    if (d.get("currency") or "").strip() == "":
        d["currency"] = "EUR"

    if isinstance(d.get("signature_present"), str):
        d["signature_present"] = d["signature_present"].strip().lower() in {"true","1","yes","oui"}

    if d.get("iban_or_rib"):
        d["iban_or_rib"] = d["iban_or_rib"].replace(" ", "")

    flags = []

    target_from_words = parse_words_amount_fr(d.get("amount_words_fr") or "")
    if d.get("amount_numeric") is not None and target_from_words is not None:
        try:
            if abs(float(d["amount_numeric"]) - float(target_from_words)) > 0.01:
                flags.append("AMOUNT_MISMATCH")
        except Exception:
            flags.append("AMOUNT_PARSE_ERROR")

    if d.get("iban_or_rib") and not iban_valid(d["iban_or_rib"]):
        flags.append("INVALID_IBAN")

    if not d["date"]:
        flags.append("DATE_MISSING")
    if not d["currency"]:
        flags.append("CURRENCY_MISSING")

    d["flags"] = flags
    return d
