import pandas as pd
from neo4j import GraphDatabase
from typing import Optional
import logging
import os
from sklearn.model_selection import train_test_split
from pykeen.triples import TriplesFactory
from pykeen.pipeline import pipeline
from data_preprocessor import DataPreprocessor


class Neo4jConnector:
    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        self._connect()
    
    def _connect(self):
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        except Exception as e:
            logging.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def get_session(self):
        if not self.driver:
            raise RuntimeError("Database connection not established")
        return self.driver.session()
    
    def close(self):
        if self.driver:
            self.driver.close()


class GraphCreator:
    @staticmethod
    def create_nodes(tx, nodes_df: pd.DataFrame):
        for _, row in nodes_df.iterrows():
            node_id = row["id:ID"]
            label = row["label:string"]
            node_type = row["type:string"]
            query = f"""
            MERGE (n:{node_type} {{id: $id}})
            SET n.label = $label
            """
            tx.run(query, id=node_id, label=label)
    
    @staticmethod
    def create_edges(tx, edges_df: pd.DataFrame):
        for _, row in edges_df.iterrows():
            start_id = row[":START_ID"]
            end_id = row[":END_ID"]
            rel_type = row[":TYPE"]
            query = f"""
            MATCH (a {{id: $start_id}})
            MATCH (b {{id: $end_id}})
            MERGE (a)-[r:{rel_type}]->(b)
            """
            tx.run(query, start_id=start_id, end_id=end_id)
    
    @staticmethod
    def clear_graph(tx):
        tx.run("MATCH (n) DETACH DELETE n")


class EmbeddingTrainer:
    def __init__(self):
        self.training_tf: Optional[TriplesFactory] = None
        self.testing_tf: Optional[TriplesFactory] = None
    
    def prepare_triples(self, edges_df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
        triples_array = edges_df[[":START_ID", ":TYPE", ":END_ID"]].values.astype(str)
        train_triples, test_triples = train_test_split(triples_array, test_size=test_size, random_state=random_state)
        self.training_tf = TriplesFactory.from_labeled_triples(train_triples)
        self.testing_tf = TriplesFactory.from_labeled_triples(test_triples)
    
    def train_transe(self, num_epochs: int = 50, batch_size: int = 128, embedding_dim: int = 100):
        if self.training_tf is None or self.testing_tf is None:
            raise ValueError("Triples not prepared. Run prepare_triples() first.")
        result = pipeline(
            training=self.training_tf,
            testing=self.testing_tf,
            model='TransE',
            training_kwargs={'num_epochs': num_epochs, 'batch_size': batch_size},
            model_kwargs={'embedding_dim': embedding_dim},
            random_seed=42,
        )
        return result
    
    def train_complex(self, num_epochs: int = 100, batch_size: int = 128, embedding_dim: int = 200):
        if self.training_tf is None or self.testing_tf is None:
            raise ValueError("Triples not prepared. Run prepare_triples() first.")
        result = pipeline(
            training=self.training_tf,
            testing=self.testing_tf,
            model='ComplEx',
            training_kwargs={'num_epochs': num_epochs, 'batch_size': batch_size},
            model_kwargs={'embedding_dim': embedding_dim},
            random_seed=42,
        )
        return result


class KnowledgeGraphBuilder:
    def __init__(self, uri: str, user: str, password: str, enable_cleaning: bool = True):
        self.connector = Neo4jConnector(uri, user, password)
        
        rules = {
            'Disease': {'min': 3, 'max': 60},
            'Symptom': {'min': 4, 'max': 80},
            'Treatment': {'min': 5, 'max': 100},
            'Cause': {'min': 4, 'max': 100}
        }
        
        self.preprocessor = DataPreprocessor(type_rules=rules, enable_cleaning=enable_cleaning)
        self.graph_creator = GraphCreator()
        self.embedding_trainer = EmbeddingTrainer()
        self.nodes_df: Optional[pd.DataFrame] = None
        self.edges_df: Optional[pd.DataFrame] = None
    
    def build_graph_from_csv(self, nodes_file: str, edges_file: str, clear_existing: bool = True):
        raw_nodes = self.preprocessor.load_csv(nodes_file, ["id:ID", "label:string", "type:string"])
        raw_edges = self.preprocessor.load_csv(edges_file, [":START_ID", ":END_ID", ":TYPE"])
        self.nodes_df, self.edges_df = self.preprocessor.process(raw_nodes, raw_edges)
        
        self.save_processed_data_to_csv()
        
        with self.connector.get_session() as session:
            if clear_existing:
                session.execute_write(self.graph_creator.clear_graph)
            session.execute_write(self.graph_creator.create_nodes, self.nodes_df)
            session.execute_write(self.graph_creator.create_edges, self.edges_df)
    
    def build_graph_from_dataframes(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame, clear_existing: bool = True):
        self.nodes_df, self.edges_df = self.preprocessor.process(nodes_df, edges_df)
        
        # Save preprocessed nodes/edges
        self.save_processed_data_to_csv()
        
        with self.connector.get_session() as session:
            if clear_existing:
                session.execute_write(self.graph_creator.clear_graph)
            session.execute_write(self.graph_creator.create_nodes, self.nodes_df)
            session.execute_write(self.graph_creator.create_edges, self.edges_df)
    
    def save_processed_data_to_csv(self, nodes_output_path: str = "nodes.csv", edges_output_path: str = "edges.csv"):
        if self.nodes_df is None or self.edges_df is None:
            raise ValueError("No processed data available. Build the graph first.")
        self.nodes_df.to_csv(nodes_output_path, index=False)
        self.edges_df.to_csv(edges_output_path, index=False)
    
    def export_graph_to_csv(self, output_dir: str = "data/exported"):
        os.makedirs(output_dir, exist_ok=True)
        nodes_path = os.path.join(output_dir, "nodes.csv")
        edges_path = os.path.join(output_dir, "edges.csv")
        
        with self.connector.get_session() as session:
            node_result = session.run("""
                MATCH (n)
                RETURN n.id as `id:ID`, n.label as `label:string`, labels(n)[0] as `type:string`
                ORDER BY n.id
            """)
            nodes_data = [{'id:ID': r['id:ID'], 'label:string': r['label:string'], 'type:string': r['type:string']} for r in node_result]
            
            edge_result = session.run("""
                MATCH (a)-[r]->(b)
                RETURN a.id as `:START_ID`, b.id as `:END_ID`, type(r) as `:TYPE`
                ORDER BY a.id, b.id
            """)
            edges_data = [{':START_ID': r[':START_ID'], ':END_ID': r[':END_ID'], ':TYPE': r[':TYPE']} for r in edge_result]
        
        pd.DataFrame(nodes_data).to_csv(nodes_path, index=False)
        pd.DataFrame(edges_data).to_csv(edges_path, index=False)
        return nodes_path, edges_path
    
    def train_embeddings(self, test_size: float = 0.2, num_epochs: int = 50, batch_size: int = 128, embedding_dim: int = 100):
        if self.edges_df is None:
            raise ValueError("Graph not built yet. Build the graph first.")
        self.embedding_trainer.prepare_triples(self.edges_df, test_size=test_size)
        result = self.embedding_trainer.train_transe(num_epochs=num_epochs, batch_size=batch_size, embedding_dim=embedding_dim)
        return result
    
    def close(self):
        self.connector.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


if __name__ == "__main__":
    config = {
        "uri": "bolt://localhost:7687",
        "user": "neo4j",
        "password": "password"
    }
    
    with KnowledgeGraphBuilder(**config, enable_cleaning=True) as builder:
        builder.build_graph_from_csv("src/data/nodes.csv", "src/data/edges.csv")
        # embedding_result = builder.train_embeddings(test_size=0.2, num_epochs=50, batch_size=64)
