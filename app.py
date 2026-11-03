import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import streamlit as st

st.set_page_config(page_title="نمونه آزمایشی هفته دوم", page_icon="🎓")
st.title("نمونه آزمایشی - دستیار دانشگاهی")
st.write("این برنامه یک فایل PDF می‌خواند و بخش مرتبط با سؤال شما را پیدا می‌کند.")

# بارگذاری مدل
@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

model = load_model()

# آپلود فایل PDF
uploaded_file = st.file_uploader("یک فایل PDF انتخاب کنید", type=["pdf"])

if uploaded_file is not None:
    # خواندن متن PDF
    pdf_document = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    full_text = ""
    for page in pdf_document:
        full_text += page.get_text()

    st.success("فایل PDF با موفقیت خوانده شد.")

    # تقسیم متن به قطعات کوچک
    chunk_size = 500
    chunks = []
    for i in range(0, len(full_text), chunk_size - 100):
        chunks.append(full_text[i:i + chunk_size])

    st.write(f"تعداد قطعات متن ساخته شده: {len(chunks)}")

    # ساخت بردارها
    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]

    # ساخت ایندکس FAISS
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))

    # دریافت سؤال
    question = st.text_input("سؤال خود را بنویسید:")

    if question:
        # پیدا کردن بخش‌های مرتبط
        question_embedding = model.encode([question])
        distances, indices = index.search(np.array(question_embedding).astype("float32"), k=2)

        st.subheader("بخش‌های مرتبط پیدا شده از داخل PDF:")
        for i, idx in enumerate(indices[0]):
            st.markdown(f"**نتیجه {i+1}:**")
            st.write(chunks[idx])
            st.write("---")