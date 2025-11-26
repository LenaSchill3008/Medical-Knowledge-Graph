import pandas as pd
import re
from typing import List, Dict


class DataPreprocessor:
    def __init__(self, type_rules: Dict[str, Dict], enable_cleaning: bool = True):
        self.type_rules = type_rules
        self.enable_cleaning = enable_cleaning

    # Clean text formatting
    def clean_text(self, entity: str) -> str:
        entity = re.sub(r'\s+', ' ', str(entity).strip())  
        entity = re.sub(r'[,;]+$', '', entity)             
        return entity.strip()

    # Validate entity based on rules
    def is_valid(self, entity: str, entity_type: str) -> bool:
        entity = self.clean_text(entity)
        if len(entity) < 3 or sum(c.isalpha() for c in entity) / len(entity) < 0.5:
            return False

        rules = self.type_rules.get(entity_type, {})
        if rules and 'min' in rules and 'max' in rules:
            if not (rules['min'] <= len(entity) <= rules['max']):
                return False

        return True

    @staticmethod
    def load_csv(file_path: str, required_columns: List[str]) -> pd.DataFrame:
        df = pd.read_csv(file_path)
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {', '.join(missing)}")
        return df

    def process(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not self.enable_cleaning:
            return nodes_df, edges_df

        # Clean node labels
        nodes_df['label:string'] = nodes_df['label:string'].apply(self.clean_text)

        # Filter valid nodes
        valid_nodes = nodes_df[nodes_df.apply(lambda r: self.is_valid(r['label:string'], r['type:string']), axis=1)]
        valid_nodes = valid_nodes.drop_duplicates(subset=['label:string', 'type:string']).reset_index(drop=True)

        valid_ids = set(valid_nodes['id:ID'])
        valid_edges = edges_df[edges_df[':START_ID'].isin(valid_ids) & edges_df[':END_ID'].isin(valid_ids)].reset_index(drop=True)

        return valid_nodes, valid_edges


if __name__ == "__main__":
    rules = {
        'Disease': {'min': 3, 'max': 60},
        'Symptom': {'min': 4, 'max': 80},
        'Treatment': {'min': 5, 'max': 100},
        'Cause': {'min': 4, 'max': 100}
    }

    processor = DataPreprocessor(type_rules=rules)
    nodes = processor.load_csv("src/data/nodes.csv", ["id:ID", "label:string", "type:string"])
    edges = processor.load_csv("src/data/edges.csv", [":START_ID", ":END_ID", ":TYPE"])
    processed_nodes, processed_edges = processor.process(nodes, edges)
