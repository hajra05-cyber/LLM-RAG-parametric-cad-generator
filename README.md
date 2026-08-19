# LLM-RAG-parametric-cad-generator
An intelligent RAG and LLM-based system for generating parametric 3D CAD models in OpenSCAD from natural-language descriptions. 

# 🎥 Demo

A short application demonstration is included in the repository:

**[App Preview RAG Testing.mp4]**

# Project Structure

# LLM-RAG-parametric-cad-generator/
│
├── Scad files webscraping and extraction code/
│   ├── SCAD file extraction
│   ├── Parameter extraction
│   ├── File cleaning
│   ├── File renaming
│   └── Rendering checks
│
# ── Data Cleaning and Preprocessing/
│   ├── Dataset preparation
│   ├── Duplicate detection
│   ├── Filename cleaning
│   ├── Non-ASCII detection
│   ├── Foreign file / abbreviation detection
│   ├── Code cleaning
│   ├── Attribution generation
│   ├── JSONL conversion
│   └── LLM-ready CSV preparation
│
# ── LLM Finetuning/
│   ├── Fine-tuning Round 1
│   ├── Fine-tuning Round 2
│   ├── Fine-tuning Round 3
│   ├── Fine-tuning Round 5
│   └── Meta Llama 2 fine-tuning pipeline
│
# ── RAG, Streamlit App and Evaluation/
│   ├── RAG Pipeline
│   ├── Retrieval evaluation
│   ├── Streamlit application
│   └── Application live testing
│
# ── App Preview RAG Testing.mp4
├── README.md
├── LICENSE
└── .gitignore


# Workflow

```text
SCAD Data
   ↓
Extraction & Cleaning
   ↓
LLM Fine-Tuning / RAG
   ↓
Streamlit Application
   ↓
Parametric CAD Code
```

# 🛠️ Technologies

Python IDE
Jupyter and google Collab Notebooks
OpenSCAD Software
RunPod for GPUs
BeautifulSoup4 for web scraping
OpenPyXL for Excel processing
Sentence Transformers for embeddings
Transformers for LLMs / fine-tuning
PyTorch for model training
PEFT for LoRA/parameter-efficient fine-tuning
Datasets for training dataset handling
Accelerate for training/inference
Pandas for data processing
NumPy for numerical processing
Scikit-learn for evaluation/data processing
Requests for web requests
LangChain for RAG orchestration
FAISS for retrieval
BM25 for retrieval
Streamlit for application


## 📄 License

See the `LICENSE` file for details.
