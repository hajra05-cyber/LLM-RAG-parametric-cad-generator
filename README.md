# LLM-RAG-parametric-cad-generator
An intelligent RAG and LLM-based system for generating parametric 3D CAD models in OpenSCAD from natural-language descriptions.

## 🎥 Demo

A short application demonstration is included in the repository:

**[App Preview RAG Testing.mp4](./App%20Preview%20RAG%20Testing.mp4)**

## 📁 Project Structure

```text
├── Data Cleaning and Preprocessing/
├── LLM Finetuning/
├── RAG, Streamlit App and Evaluation/
├── Scad files webscraping and extraction code/
├── App Preview RAG Testing.mp4
├── README.md
├── LICENSE
└── .gitignore
```

### Data Cleaning and Preprocessing

Contains notebooks for cleaning, deduplication, filename processing, validation, and preparing SCAD data for LLM use.

### SCAD File Extraction

Contains code for web scraping, extracting SCAD files and parameters, cleaning files, and checking rendering.

### LLM Fine-Tuning

Contains multiple fine-tuning experiments and training pipelines using the prepared dataset.

### RAG & Streamlit App

Contains the RAG pipeline, retrieval evaluation, Streamlit application, and live testing code.

## 🔄 Workflow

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

## 🛠️ Technologies

* Python
* Jupyter Notebooks
* LLM Fine-Tuning
* Retrieval-Augmented Generation (RAG)
* Streamlit
* OpenSCAD / SCAD
* Data Processing & Evaluation

## 📄 License

See the `LICENSE` file for details.
