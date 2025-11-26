import streamlit as st
import pandas as pd
from neo4j import GraphDatabase
from langchain_openai import AzureChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, AIMessage
import os
from dotenv import load_dotenv
import json
import logging
from typing import List, Dict, Any, Optional
import re

load_dotenv()

class GraphRAG:    
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 azure_endpoint: str, api_key: str, deployment_name: str, api_version: str = "2024-02-15-preview"):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.llm = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=api_key,
            azure_deployment=deployment_name,
            api_version=api_version,
            temperature=0.1
        )
        
        self.graph_schema = None
        self._load_graph_schema()
        
        # Cypher generation prompt
        self.cypher_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert Neo4j Cypher query generator for a medical knowledge graph.

Graph Schema:
{schema}

Rules for generating Cypher queries:
1. Always use MATCH clauses to find nodes and relationships
2. Use WHERE clauses for filtering
3. Return relevant information using RETURN clause
4. Use LIMIT to control result size (default: 20)
5. For medical conditions, symptoms, causes, and treatments, look for relevant node types and relationships
6. Be case-insensitive in your searches using toLower() when needed
7. Use CONTAINS or STARTS WITH for partial text matching
8. When looking for related information, traverse relationships appropriately

Common query patterns:
- Finding symptoms of a disease: MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
- Finding treatments: MATCH (d:Disease)-[:TREATED_BY]->(t:Treatment)
- Finding causes: MATCH (d:Disease)-[:CAUSED_BY]->(c:Cause)
- Finding related diseases: MATCH (d1:Disease)-[:RELATED_TO]->(d2:Disease)

Return only the Cypher query, no explanations or markdown formatting."""),
            ("human", "Generate a Cypher query for: {question}")
        ])
        
        # Response generation prompt
        self.response_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful medical knowledge assistant. Based on the Cypher query results from a medical knowledge graph, provide a clear, informative response to the user's question.

Guidelines:
1. Provide accurate information based on the query results
2. Organize information clearly (use bullet points, lists when appropriate)
3. If no results found, explain that politely
4. Include relevant medical disclaimers when appropriate
5. Be conversational but professional
6. Highlight important medical information
7. If the data seems incomplete, mention that

Medical Disclaimer: Always remind users that this information is for educational purposes and they should consult healthcare professionals for medical advice."""),
            ("human", """User Question: {question}

Cypher Query: {cypher_query}

Query Results: {results}

Please provide a helpful response based on this information.""")
        ])

    def _load_graph_schema(self):
        with self.driver.session() as session:
            # Get node labels
            nodes = session.run("CALL db.labels() YIELD label RETURN label").data()
            
            # Get relationship types
            relationships = session.run("CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType").data()
            
            # Get sample data to understand structure better
            sample_data = session.run("MATCH (n) RETURN labels(n) as node_labels, keys(n) as properties, n LIMIT 10").data()
            
            # Extract property information from sample data
            sample_props = {}
            for record in sample_data:
                node_labels = record['node_labels']
                properties = record['properties']
                
                for label in node_labels:
                    if label not in sample_props:
                        sample_props[label] = set()
                    sample_props[label].update(properties)
            
            # Convert sets to lists for JSON serialization
            sample_props = {label: list(props) for label, props in sample_props.items()}
            
            self.graph_schema = {
                "nodes": nodes,
                "relationships": relationships,
                "sample_properties": sample_props,
                "sample_data": sample_data[:5]
            }

    def get_schema_summary(self) -> str:
        if not self.graph_schema:
            return "Schema not available"
        
        schema_text = "Node Types:\n"
        for node in self.graph_schema["nodes"]:
            schema_text += f"- {node['label']}\n"
        
        schema_text += "\nRelationship Types:\n"
        for rel in self.graph_schema["relationships"]:
            schema_text += f"- {rel['relationshipType']}\n"
        
        if self.graph_schema["sample_properties"]:
            schema_text += "\nSample Properties:\n"
            for label, props in self.graph_schema["sample_properties"].items():
                schema_text += f"- {label}: {props}\n"
        
        return schema_text

    def generate_cypher_query(self, question: str) -> str:
        try:
            schema = self.get_schema_summary()
            formatted_prompt = self.cypher_prompt.format_messages(
                schema=schema,
                question=question
            )
            
            response = self.llm.invoke(formatted_prompt)
            cypher_query = response.content.strip()
            
            # Clean up the query 
            cypher_query = re.sub(r'```cypher\n?', '', cypher_query)
            cypher_query = re.sub(r'```\n?', '', cypher_query)
            cypher_query = cypher_query.strip()
            
            return cypher_query
            
        except Exception as e:
            logging.error(f"Error generating Cypher query: {e}")
            return "MATCH (n) RETURN n LIMIT 10"

    def execute_cypher_query(self, cypher_query: str) -> List[Dict[str, Any]]:
        try:
            with self.driver.session() as session:
                result = session.run(cypher_query)
                records = []
                for record in result:
                    record_dict = {}
                    for key in record.keys():
                        value = record[key]
                        # Convert Neo4j nodes/relationships to dictionaries
                        if hasattr(value, '_properties'):
                            record_dict[key] = dict(value._properties)
                        else:
                            record_dict[key] = value
                    records.append(record_dict)
                return records
        except Exception as e:
            logging.error(f"Error executing Cypher query: {e}")
            return [{"error": f"Query execution failed: {str(e)}"}]

    def generate_response(self, question: str, cypher_query: str, results: List[Dict[str, Any]]) -> str:
        try:
            formatted_prompt = self.response_prompt.format_messages(
                question=question,
                cypher_query=cypher_query,
                results=json.dumps(results, indent=2, default=str)
            )
            
            response = self.llm.invoke(formatted_prompt)
            return response.content
            
        except Exception as e:
            logging.error(f"Error generating response: {e}")
            return f"I encountered an error while processing your question: {str(e)}"

    def query(self, question: str) -> tuple[str, str, List[Dict[str, Any]], str]:
        # Generate Cypher query
        cypher_query = self.generate_cypher_query(question)
        
        # Execute query
        results = self.execute_cypher_query(cypher_query)
        
        # Generate response
        response = self.generate_response(question, cypher_query, results)
        
        return cypher_query, response, results, self.get_schema_summary()

    def close(self):
        if self.driver:
            self.driver.close()

def init_streamlit():
    st.set_page_config(
        page_title="Medical Knowledge Graph Chat",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )

def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "graph_rag" not in st.session_state:
        st.session_state.graph_rag = None

def create_sidebar():
    st.sidebar.title("Medical Knowledge Graph")
    st.sidebar.markdown("Query your medical knowledge graph using natural language!")
    
    with st.sidebar.expander("Configuration", expanded=False):
        # Neo4j Configuration
        st.subheader("Neo4j Database")
        neo4j_uri = st.text_input("Neo4j URI", value="bolt://localhost:7687", key="neo4j_uri")
        neo4j_user = st.text_input("Neo4j Username", value="neo4j", key="neo4j_user")
        neo4j_password = st.text_input("Neo4j Password", type="password", key="neo4j_password")
        
        # Azure OpenAI Configuration
        st.subheader("Azure OpenAI")
        azure_endpoint = st.text_input("Azure Endpoint", 
                                     value=os.getenv("AZURE_OPENAI_ENDPOINT", ""), 
                                     key="azure_endpoint")
        api_key = st.text_input("API Key", 
                               value=os.getenv("OPENAI_API_KEY", ""), 
                               type="password", 
                               key="api_key")
        deployment_name = st.text_input("Deployment Name", 
                                       value=os.getenv("AZURE_OPENAI_DEPLOYMENT", ""), 
                                       key="deployment_name")
        
        if st.button("Connect to Knowledge Graph"):
            try:
                with st.spinner("Connecting to knowledge graph..."):
                    graph_rag = GraphRAG(
                        neo4j_uri=neo4j_uri,
                        neo4j_user=neo4j_user,
                        neo4j_password=neo4j_password,
                        azure_endpoint=azure_endpoint,
                        api_key=api_key,
                        deployment_name=deployment_name
                    )
                    st.session_state.graph_rag = graph_rag
                    st.success("Connected successfully!")
            except Exception as e:
                st.error(f"Connection failed: {str(e)}")
    
    with st.sidebar.expander("Example Queries", expanded=True):
        example_queries = [
            "What are the symptoms of diabetes?",
            "How is hypertension treated?",
            "What causes heart disease?",
            "Show me all symptoms related to respiratory diseases",
            "What treatments are available for Acromegaly?",
            "Find diseases that cause chest pain"
        ]
        
        for query in example_queries:
            if st.button(f"{query}", key=f"example_{hash(query)}"):
                st.session_state.example_query = query

def display_chat_messages():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show technical details if available
            if message["role"] == "assistant" and "details" in message:
                with st.expander("Technical Details"):
                    st.code(message["details"]["cypher_query"], language="cypher")
                    if message["details"]["results"]:
                        st.json(message["details"]["results"][:5])  

def process_user_query(user_query: str):
    if not st.session_state.graph_rag:
        st.error("Please connect to the knowledge graph first!")
        return
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            cypher_query, response, results, schema = st.session_state.graph_rag.query(user_query)
        
        st.markdown(response)
        
        with st.expander("Technical Details"):
            st.subheader("Generated Cypher Query:")
            st.code(cypher_query, language="cypher")
            
            st.subheader("Query Results:")
            if results and not any("error" in result for result in results):
                st.json(results[:5])  # Show first 5 results
                if len(results) > 5:
                    st.info(f"Showing first 5 of {len(results)} results")
            else:
                st.warning("No results found or query error occurred")
    
    # Add assistant message with details
    st.session_state.messages.append({
        "role": "assistant", 
        "content": response,
        "details": {
            "cypher_query": cypher_query,
            "results": results[:5] if results else []
        }
    })

def main():
    init_streamlit()
    init_session_state()
    
    st.title("🏥 Medical Knowledge Graph Chat")
    st.markdown("Ask questions about medical conditions, symptoms, treatments, and causes in natural language!")
    
    create_sidebar()
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        display_chat_messages()
        
        if "example_query" in st.session_state:
            user_query = st.session_state.example_query
            del st.session_state.example_query
            process_user_query(user_query)
            st.rerun()
        
        if user_query := st.chat_input("Ask about medical conditions, symptoms, treatments..."):
            process_user_query(user_query)
            st.rerun()
    
    with col2:
        st.subheader("Graph Status")
        if st.session_state.graph_rag:
            st.success("Connected")
            
            with st.expander("Graph Schema"):
                schema = st.session_state.graph_rag.get_schema_summary()
                st.text(schema)
            
            if st.button("Clear Chat"):
                st.session_state.messages = []
                st.rerun()
                
        else:
            st.warning("Not Connected")
            st.info("Configure connection in sidebar")

if __name__ == "__main__":
    main()