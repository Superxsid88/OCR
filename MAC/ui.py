
import streamlit as st, requests, json
st.set_page_config(page_title="French Cheque → JSON (VLM GPU 4-bit)", page_icon="🏦", layout="wide")
st.title("🏦 French Cheque → JSON (Qwen2-VL-2B • GPU 4-bit)")

api = st.text_input("API base", "http://127.0.0.1:5007")
file = st.file_uploader("Upload cheque image", type=["jpg","jpeg","png","tif","tiff","bmp","jpeg","JPEG"])

if file and st.button("Process"):
    with st.spinner("Running model (GPU 4-bit spillover to CPU if needed)…"):
        r = requests.post(f"{api}/predict", files={"file": (file.name, file.getvalue(), file.type or 'image/jpeg')})
    if r.ok:
        data = r.json()
        col1, col2 = st.columns(2)
        with col1:
            st.image(file.getvalue(), caption="Uploaded cheque", use_column_width=True)
        with col2:
            st.subheader("Extracted JSON")
            st.code(json.dumps(data["result"], ensure_ascii=False, indent=2), language="json")
            flags = data["result"].get("flags") or []
            if flags:
                st.error("Flags: " + ", ".join(flags))
        with st.expander("Raw model output (debug)"):
            st.write(data.get("model_text",""))
    else:
        st.error(f"API error: {r.status_code}\n{r.text}")
