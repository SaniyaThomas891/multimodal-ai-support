
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="AI Customer Support",
    page_icon="🤖",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/customer-support"

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.title {
    font-size: 36px;
    font-weight: 700;
    color: #17365d;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
.result-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="title">🤖 AI Customer Support</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload a product image and get intelligent damage analysis and policy-based support.</div>',
    unsafe_allow_html=True
)

st.divider()

# Main layout
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("📷 Product Image")

    uploaded_file = st.file_uploader(
        "Upload a damaged product image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file:
        st.image(
            uploaded_file,
            caption="Uploaded product image",
            use_container_width=True
        )

with right_col:
    st.subheader("💬 Customer Question")

    question = st.text_area(
        "Describe your problem",
        placeholder="Example: My product arrived damaged. Can I get a replacement?",
        height=150
    )

    analyze_button = st.button(
        "🔍 Analyze & Get Support",
        use_container_width=True,
        type="primary"
    )

# Process request
if analyze_button:

    if uploaded_file is None:
        st.warning("Please upload a product image.")

    elif not question.strip():
        st.warning("Please enter your question.")

    else:
        with st.spinner(
            "Analyzing image and generating customer support response..."
        ):

            try:
                uploaded_file.seek(0)

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                data = {
                    "question": question
                }

                response = requests.post(
                    API_URL,
                    files=files,
                    data=data,
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                damage = result["damage_analysis"]
                support = result["customer_support"]

                st.success("Analysis completed successfully!")

                # Damage analysis
                st.divider()
                st.subheader("🔎 Damage Analysis")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Damage",
                        damage["predicted_damage"]
                    )

                with col2:
                    st.metric(
                        "Model Confidence",
                        f'{damage["confidence"]:.2f}%'
                    )

                # Customer support response
                st.divider()
                st.subheader("🤖 AI Support Response")

                st.markdown(
                    f'<div class="result-card">{support["answer"]}</div>',
                    unsafe_allow_html=True
                )

                # Retrieved policy context
                with st.expander("📄 View Retrieved Policy Context"):
                    st.write(support["context"])

            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to the API: {e}")

            except Exception as e:
                st.error(f"Something went wrong: {e}")

# Footer
st.divider()
st.caption(
    "Powered by ResNet18 • RAG • Qdrant • CrossEncoder • Groq • FastAPI"
)
