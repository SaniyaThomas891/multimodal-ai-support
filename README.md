# Multimodal AI Customer Support Platform

An AI-powered customer support platform that combines **Computer Vision, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs)** to help customers report damaged products and receive intelligent, policy-based support.

## Overview

Traditional customer support systems often require manual image inspection and searching through policy documents.

This project brings these capabilities together in one application:

- **Image-based damage detection:** Identifies product damage categories using a fine-tuned ResNet18 model.
- **AI-powered customer support:** Uses RAG to retrieve relevant information from support policy documents.
- **LLM-based responses:** Uses Groq-powered LLM generation to produce contextual customer support answers.
- **Web application:** Provides an interactive Streamlit interface.
- **REST API:** Exposes functionality through FastAPI.

## Key Features

### 1. Product Damage Detection
- Upload a product image.
- Predict the damage category using a fine-tuned ResNet18 model.
- Display the predicted category and confidence score.

### 2. Retrieval-Augmented Generation (RAG)
- Process support policy documents.
- Split documents into smaller chunks.
- Generate vector embeddings using Sentence Transformers.
- Store embeddings in Qdrant.
- Retrieve relevant context for customer questions.
- Rerank retrieved results using a CrossEncoder.

### 3. AI Customer Support
- Generate answers using retrieved policy information.
- Incorporate image damage predictions into the customer support workflow.
- Provide contextual answers using a Groq-hosted LLM.

### 4. Integrated Application
- Streamlit frontend for customer interaction.
- FastAPI backend for model inference and RAG.
- Combined image and text-based support workflow.

## System Architecture

```text
             Customer
                 |
                 v
        Streamlit Frontend
                 |
                 v
           FastAPI Backend
                 |
          +------+------+
          |             |
          v             v
    Image Upload    Customer Question
          |             |
          v             v
      ResNet18      Text Embedding
       Model             |
          |              v
          |          Qdrant DB
          |              |
          |              v
          |         CrossEncoder
          |           Reranking
          |              |
          +------+-------+
                 |
                 v
          Retrieved Context
                 |
                 v
             Groq LLM
                 |
                 v
       AI Customer Support
                 |
                 v
          Customer Response
```

## Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | ResNet18, PIL |
| Embeddings | Sentence Transformers |
| Vector Database | Qdrant |
| RAG | Retrieval, chunking, reranking |
| LLM | Groq API |
| Backend | FastAPI |
| Frontend | Streamlit |
| Evaluation | Ragas |
| Version Control | Git, GitHub |

## Model Performance

The fine-tuned ResNet18 model achieved the following results:

| Metric | Result |
|---|---:|
| Test Accuracy | 93.67% |
| Validation Accuracy | 92.75% |
| Macro F1-score | Approximately 0.94 |

The model was trained to classify seven product damage categories.

## RAG Evaluation

The RAG pipeline was evaluated using Ragas on a set of 10 evaluation questions.

| Metric | Score |
|---|---:|
| Faithfulness | 84.17% |
| Answer Relevancy | 73.24% |
| Context Precision | 90% |
| Context Recall | 90% |

These results provide an initial evaluation of answer quality and retrieval performance.

## Project Structure

```text
multimodal-ai-support/
│
├── app.py
├── frontend.py
├── .gitignore
├── README.md
├── ragas_evaluation_results.csv
│
├── data/
│   └── raw/
│       └── documents/
│           └── return_policy.txt
│
├── notebooks/
│   ├── d1.ipynb
│   ├── rag_document_processing.ipynb
│   └── vision_dataset_eda.ipynb
│
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SaniyaThomas891/multimodal-ai-support.git
cd multimodal-ai-support
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your API key to GitHub.

### 5. Prepare the model and vector database

The trained model checkpoint and local Qdrant database are not included in this repository.

- Place the trained ResNet18 checkpoint at the path expected by `app.py`.
- Follow the document-processing notebook to generate embeddings and initialize the Qdrant collection.

### 6. Start the FastAPI backend

```bash
python -m uvicorn app:app
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Start the Streamlit frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend.py
```

Open:

```text
http://localhost:8501
```

## Future Improvements

- Add out-of-distribution image detection.
- Improve confidence-based prediction handling.
- Expand the support knowledge base.
- Implement agentic workflows for automated support actions.
- Add production deployment and monitoring.
- Improve RAG response quality through further evaluation.

## Author

**Saniya Thomas**

GitHub: [SaniyaThomas891](https://github.com/SaniyaThomas891)

---

*This project demonstrates an end-to-end AI application integrating computer vision, retrieval-augmented generation, LLMs, vector databases, and API development.*