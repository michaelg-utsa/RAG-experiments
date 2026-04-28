# Assignment 4: Retrieval Augmented Generation

## Track Declaration

This repository implements **Track A — Text RAG (Short)**.

It uses the assignment’s **“no API keys”** option.

## Hugging Face Datasets and Models Used

| Resource | Type | Purpose |
| --- | --- | --- |
| `wikimedia/wikipedia` config `20231101.simple` | Dataset | Source for the Simple English Wikipedia starter corpus. |
| `sentence-transformers/all-MiniLM-L6-v2` | Embedding model | Used to embed the starter Wikipedia passages, the added Part 2 text files, and user queries. |