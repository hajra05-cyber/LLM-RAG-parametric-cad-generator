# LLM-RAG-parametric-cad-generator
An intelligent RAG and LLM-based system for generating parametric 3D CAD models in OpenSCAD from natural-language descriptions. 

# 🎥 Demo

A short application demonstration is included in the repository:

**[App Preview RAG Testing.mp4]**

## 📁 Project Structure

- **Scad files webscraping and extraction code/**
  - SCAD file extraction
  - Parameter extraction
  - File cleaning
  - File renaming
  - Rendering checks

- **Data Cleaning and Preprocessing/**
  - Dataset preparation
  - Duplicate detection
  - Filename cleaning
  - Non-ASCII detection
  - Foreign file / abbreviation detection
  - Code cleaning
  - Attribution generation
  - JSONL conversion
  - LLM-ready CSV preparation

- **LLM Finetuning/**
  - Fine-tuning Round 1
  - Fine-tuning Round 2
  - Fine-tuning Round 3
  - Meta Llama 2 fine-tuning pipeline

- **RAG, Streamlit App and Evaluation/**
  - RAG pipeline
  - Retrieval evaluation
  - Streamlit application
  - Application live testing

- **App Preview RAG Testing.mp4**
  - Application demonstration

- **README.md**
  - Project documentation

- **LICENSE**
  - Project license

- **.gitignore**
  - Git configuration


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

## 🛠️ Technologies & Tools

### Tools & Platforms
- Python
- Jupyter Notebook & Google Colab
- OpenSCAD
- RunPod

### Libraries & Frameworks
- Pandas, NumPy, OpenPyXL
- BeautifulSoup4, Requests
- Transformers, PyTorch, PEFT
- Datasets, Accelerate
- Sentence Transformers
- LangChain
- FAISS & BM25
- Scikit-learn
- Streamlit


## 📄 License

See the `LICENSE` file for details.
