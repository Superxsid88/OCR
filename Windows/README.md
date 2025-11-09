# Cheque VLM Demo — GPU (4-bit)

**Model:** `Qwen/Qwen2-VL-2B-Instruct` in **4‑bit (bitsandbytes)** with spillover to CPU.  
Optimized for small GPUs like **RTX 3050 (4 GB)**.

## 1) Install GPU stack (Windows, CUDA 12.1)
```powershell
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
pip install -r requirements-gpu.txt
```
If downloads are slow:
```powershell
pip install -U hf-transfer
setx HF_HUB_ENABLE_HF_TRANSFER 1
```

## 2) Run API
```powershell
uvicorn server_gpu:app --host 127.0.0.1 --port 5007 --workers 1
```
Env vars:
- `LOAD_IN_4BIT=1` (default) or `0` to disable 4-bit.
- `MODEL_ID=Qwen/Qwen2-VL-2B-Instruct` (change if you have more VRAM).
- `CUDA_DEVICE=0` choose GPU index.
- Adjust VRAM cap in `server_gpu.py` → `max_memory['cuda:0']="3.5GiB"` if needed.

## 3) Run UI
```powershell
streamlit run ui.py
```
Set API base to `http://127.0.0.1:5007`, upload a cheque, see JSON + flags.

## Notes
- If you hit CUDA OOM, reduce the GPU cap or set `LOAD_IN_4BIT=0` (8/16‑bit offload).
- The validator enforces date normalization, FR number words ↔ digits, and IBAN mod‑97.
- Same API & schema as CPU demo; later you can plug in a LoRA adapter on a bigger GPU.
