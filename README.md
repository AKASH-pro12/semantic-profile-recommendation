# Semantic Profile Recommendation System

An AI-powered profile recommendation system that recommends compatible users based on semantic similarity, shared interests, age difference, and location.

The system combines **Sentence Transformers, Random Forest, FastAPI, Streamlit, and an LLM** to generate recommendations along with natural-language explanations.

## Features

- Semantic similarity between user profiles
- Interest overlap calculation
- Age difference analysis
- Same-country feature
- Random Forest based match prediction
- Top profile recommendations
- FastAPI REST API
- Streamlit frontend
- LLM-generated recommendation explanations
- Interactive Swagger API documentation

## Technology Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- Random Forest

### Backend

- FastAPI
- Uvicorn

### LLM

- LangChain
- Groq
- Qwen LLM

### Frontend

- Streamlit

## System Architecture

```text
User Dataset
     ↓
Data Preprocessing
     ↓
Clean User Profiles
     ↓
Sentence Transformer Embeddings
     ↓
Semantic Similarity
     ↓
Feature Engineering
     ↓
Random Forest
     ↓
Match Probability
     ↓
Recommendation Engine
     ↓
FastAPI
     ↓
Streamlit Frontend
     ↓
LLM Explanation
     ↓
Recommended Profiles