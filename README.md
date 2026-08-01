# 📄 Document Intelligence AI

> An industry-oriented Document Intelligence system that uses **LayoutLMv3** to understand the structure and semantic role of text within document images.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![Hugging%20Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?logo=huggingface)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b?logo=streamlit)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🚀 Project Overview

**Document Intelligence AI** is a deep learning application designed to analyze document images and classify individual document elements based on their **text and spatial layout**.

Unlike traditional text-only NLP systems, this project uses **LayoutLMv3**, a multimodal transformer architecture that combines:

- 📝 Text information
- 📍 2D document coordinates
- 🖼️ Visual document information

The trained model performs **token-level classification** and identifies document elements such as questions, answers, headers, and other content.

The complete inference pipeline is integrated into a **Streamlit web application**, allowing users to upload a document image and its corresponding annotation JSON file and visualize the model predictions directly on the document.

---

## 🎯 Key Features

- 📄 Upload document images
- 📑 Upload corresponding annotation JSON files
- 🤖 LayoutLMv3-based document understanding
- 🧠 Token-level classification
- 📍 Layout-aware predictions using bounding boxes
- 🎨 Visual annotation of predicted document elements
- 📊 Total detected word count
- 🖥️ Interactive Streamlit interface
- ⚡ Local model inference
- 📥 Prediction output generation
- 🧩 Modular inference and visualization architecture

---

## 🧠 Model Architecture

The core model used in this project is:

**LayoutLMv3ForTokenClassification**

LayoutLMv3 is particularly suitable for document intelligence because it processes multiple types of information simultaneously.

### Multimodal Input

```text
                 Document Image
                       │
                       ▼
              ┌─────────────────┐
              │  Text / Words   │
              └────────┬────────┘
                       │
                       ▼
              ┌─────────────────┐
              │ Bounding Boxes  │
              └────────┬────────┘
                       │
                       ▼
              ┌─────────────────┐
              │   LayoutLMv3    │
              │ Transformer     │
              └────────┬────────┘
                       │
                       ▼
             Token Classification
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
      Question       Answer       Header
                       │
                       ▼
                     Other
