import os
import fitz
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
import ollama

st.set_page_config(page_title="دستیار هوشمند دانشگاهی", page_icon="🎓", layout="centered")
st.title("دستیار هوشمند دانشگاهی - نسخه MVP")
st.write("این سیستم بر اساس اسناد موجود در پوشه documents به سؤالات پاسخ می‌دهد.")

# ------------------- بارگذاری مدل Embedding -------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

model = load_embedding_model()

# ------------------- خواندن اسناد از پوشه documents -------------------
@st.cache_data
def load_documents():
    docs_folder = "documents"
    all_chunks = []
    sources = []

    if not os.path.exists(docs_folder):
        return [], []

    for filename in os.listdir(docs_folder):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(docs_folder, filename)
            try:
                doc = fitz.open(path)
                text = ""
                for page in doc:
                    text += page.get_text()
                doc.close()

                # تقسیم به قطعات
                chunk_size = 600
                for i in range(0, len(text), chunk_size - 100):
                    chunk = text[i:i + chunk_size].strip()
                    if len(chunk) > 50:
                        all_chunks.append(chunk)
                        sources.append(filename)
            except Exception as e:
                st.warning(f"خطا در خواندن {filename}: {e}")

    return all_chunks, sources

chunks, sources = load_documents()

if len(chunks) == 0:
    st.error("هیچ فایل PDF داخل پوشه documents پیدا نشد. لطفاً چند فایل آیین‌نامه داخل آن قرار دهید.")
    st.stop()

st.success(f"تعداد قطعات بارگذاری‌شده از اسناد: {len(chunks)}")

# ------------------- ساخت ایندکس FAISS -------------------
@st.cache_resource
def build_index(_chunks):
    embeddings = model.encode(_chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))
    return index

index = build_index(chunks)

# ------------------- رابط کاربری -------------------
question = st.text_input("سؤال خود را بنویسید:", placeholder="مثلاً: شرایط حذف درس چیست؟")

if question:
    with st.spinner("در حال جستجو و تولید پاسخ..."):
        # پیدا کردن بخش‌های مرتبط
        q_emb = model.encode([question])
        D, I = index.search(np.array(q_emb).astype("float32"), k=3)

        relevant_chunks = []
        used_sources = set()
        for idx in I[0]:
            relevant_chunks.append(chunks[idx])
            used_sources.add(sources[idx])

        context = "\n\n".join(relevant_chunks)

        # ساخت پرامپت برای مدل زبانی
        prompt = f"""شما یک دستیار دانشگاهی هستید. فقط بر اساس متن زیر به سؤال پاسخ بده.
اگر جواب داخل متن نبود، بگو «اطلاعات کافی در اسناد موجود نیست».

متن اسناد:
{context}

سؤال: {question}

پاسخ:"""

        try:
            response = ollama.chat(model="llama3.2", messages=[
                {"role": "user", "content": prompt}
            ])
            answer = response["message"]["content"]
        except Exception as e:
            answer = f"خطا در ارتباط با مدل زبانی: {e}\n\nلطفاً مطمئن شوید Ollama در حال اجراست."

        # نمایش نتیجه
        st.subheader("پاسخ سیستم:")
        st.write(answer)

        st.subheader("منابع استفاده شده:")
        for src in used_sources:
            st.write(f"- {src}")

        with st.expander("بخش‌های مرتبط پیدا شده از اسناد"):
            for i, chunk in enumerate(relevant_chunks):
                st.markdown(f"**بخش {i+1}:**")
                st.write(chunk)
                st.write("---")