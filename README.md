# Medical Knowledge Graph Portfolio

This repository contains a workflow to build a medical knowledge graph, extract embeddings, and explore relationships between medical entities such as diseases, symptoms, and treatments. It also includes a Streamlit chat application for interacting with the knowledge graph.

---

## Setup

1. **Install dependencies**

```bash
pip install -r requirements.txt
```

2. **Set up Neo4j**

Ensure Neo4j is running and accessible:

```text
uri = "bolt://localhost:7687"
user = "neo4j"
password = "password"
```

3. **Set up Azure OpenAI**

Copy `.env.example` to `.env` and fill in your credentials:

```text
ENDPOINT=<your-endpoint>
DEPLOYMENT=<your-deployment>
API_KEY=<your-api-key>
```

---

## Usage

1. **Load and preprocess medical data**

```bash
./.venv/bin/python src/medical_data_loader.py
```

This will generate `medical_data.csv` in the `data/` folder.

2. **Extract nodes and edges**

```bash
./.venv/bin/python src/medical_data_extractor.py
```

This will generate `nodes.csv` and `edges.csv` in the `data/` folder.

3. **Build the knowledge graph in Neo4j**

```bash
./.venv/bin/python src/knowledge_graph_builder.py
```

4. **Run the chat application**

```bash
streamlit run src/chat_app.py
```

---

## Project Structure

* `src/` – Source code for data loading, extraction, graph building, and the chat app.
* `data/` – Contains extracted `medical_data.csv`, `nodes.csv`, and `edges.csv`.
* `analysis/` – Jupyter notebooks exploring logical inference, knowledge graph embeddings, and analyses.

---

## Notes

* Make sure Neo4j is running before building the knowledge graph.
* Embeddings and analyses rely on clean and standardized data; consider mapping to SNOMED CT for better results.
* The `.env.example` file contains all necessary credentials for Azure OpenAI and other environment variables.
