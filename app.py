import streamlit as st
import pymupdf
import re
from sentence_transformers import SentenceTransformer, util


# -------------------------------
# 1. Page configuration
# -------------------------------

st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📄"
)

st.title("📄 Intelligent Document Assistant")
st.write("Upload a PDF and ask questions about its contents.")


# -------------------------------
# 2. Load the embedding model
# -------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# -------------------------------
# 3. Split text into chunks
# -------------------------------

def split_into_chunks(text, chunk_size=500, overlap=100):

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):

        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -------------------------------
# 4. Generate embeddings
# -------------------------------

@st.cache_data(show_spinner=False)
def create_embeddings(chunk_texts):

    model = load_model()

    embeddings = model.encode(
        list(chunk_texts),
        convert_to_numpy=True
    )

    return embeddings


# -------------------------------
# 5. Upload PDF
# -------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:

    try:

        pdf_bytes = uploaded_file.getvalue()

        document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        pages = []

        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text()

            pages.append((page_number, page_text))

        document.close()

        st.success("PDF uploaded and text extracted successfully!")

        # -------------------------------
        # 6. Create text chunks
        # -------------------------------

        all_chunks = []

        for page_number, page_text in pages:

            page_chunks = split_into_chunks(page_text)

            for chunk in page_chunks:

                all_chunks.append({
                    "page": page_number,
                    "text": chunk
                })

        st.info(f"Total text chunks created: {len(all_chunks)}")

        if not all_chunks:

            st.warning("No readable text was found in this PDF.")

        else:

            # -------------------------------
            # 7. Generate chunk embeddings
            # -------------------------------

            chunk_texts = tuple(
                chunk["text"] for chunk in all_chunks
            )

            with st.spinner("Generating document embeddings..."):

                chunk_embeddings = create_embeddings(chunk_texts)

            st.success("Document embeddings generated successfully!")

            # -------------------------------
            # 8. Ask a question
            # -------------------------------

            question = st.text_input(
                "Ask a question about your document:"
            )

            if st.button("Search Document"):

                if question.strip():

                    with st.spinner("Searching for relevant information..."):

                        model = load_model()

                        question_embedding = model.encode(
                            question,
                            convert_to_numpy=True
                        )

                        # -------------------------------
                        # 9. Calculate cosine similarity
                        # -------------------------------

                        similarity_scores = util.cos_sim(
                            question_embedding,
                            chunk_embeddings
                        )[0]

                        # Get the five highest-scoring chunks
                        top_results = similarity_scores.argsort(descending=True
                        )[:5]

                    st.subheader("Relevant information found")

                    for index in top_results:

                        chunk_index = int(index)

                        score = float(
                            similarity_scores[chunk_index]
                        )

                        result = all_chunks[chunk_index]

                        st.markdown(
                            f"**Source: Page {result['page']}**"
                        )

                        st.write(result["text"])

                        st.caption(
                            f"Similarity score: {score:.4f}"
                        )

                        st.divider()

                else:

                    st.warning("Please enter a question.")

            # -------------------------------
            # 10. Display extracted text
            # -------------------------------

            with st.expander("View extracted document text"):

                for page_number, page_text in pages:

                    st.subheader(f"Page {page_number}")

                    st.text(page_text)

    except Exception as e:

        st.error(f"An error occurred: {e}")