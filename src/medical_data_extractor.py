import pandas as pd
import re
from typing import List
import os


class MedicalDataExtractor:
    def __init__(self):
        self.nodes_data = []
        self.edges_data = []
        self.disease_counter = 1
        self.symptom_counter = 1
        self.cause_counter = 1
        self.treatment_counter = 1
        self.entity_to_id = {}
    
    def extract_from_csv(self, input_file: str, output_dir: str = "src/data"):
        df = pd.read_csv(input_file)
        
        for _, row in df.iterrows():
            disease = row['disease'].strip()
            symptoms = self._parse_list_field(row['symptoms'])
            causes = self._parse_list_field(row['causes'])
            treatments = self._parse_list_field(row['treatments'])
            
            disease_id = self._add_node(disease, 'Disease')
            
            for symptom in symptoms:
                if symptom:
                    symptom_id = self._add_node(symptom, 'Symptom')
                    self._add_edge(disease_id, symptom_id, 'HAS_SYMPTOM')
            
            for cause in causes:
                if cause:
                    cause_id = self._add_node(cause, 'Cause')
                    self._add_edge(disease_id, cause_id, 'CAUSED_BY')
            
            for treatment in treatments:
                if treatment:
                    treatment_id = self._add_node(treatment, 'Treatment')
                    self._add_edge(disease_id, treatment_id, 'TREATED_WITH')
        
        os.makedirs(output_dir, exist_ok=True)
        
        nodes_df = pd.DataFrame(self.nodes_data)
        edges_df = pd.DataFrame(self.edges_data)
        
        nodes_file = os.path.join(output_dir, 'nodes.csv')
        edges_file = os.path.join(output_dir, 'edges.csv')
        
        nodes_df.to_csv(nodes_file, index=False)
        edges_df.to_csv(edges_file, index=False)
        
        return nodes_file, edges_file
    
    def _parse_list_field(self, field_value) -> List[str]:
        if pd.isna(field_value) or not field_value:
            return []
        
        items = [item.strip() for item in str(field_value).split(',')]
        
        cleaned_items = []
        for item in items:
            if item and len(item) > 2:
                item = re.sub(r'^\s*-\s*', '', item)
                item = re.sub(r'\s+', ' ', item)
                item = item.strip()
                
                if item:
                    cleaned_items.append(item)
        
        return cleaned_items
    
    def _add_node(self, label: str, node_type: str) -> str:
        entity_key = (label.lower().strip(), node_type)
        
        if entity_key in self.entity_to_id:
            return self.entity_to_id[entity_key]
        
        if node_type == 'Disease':
            node_id = f'D{self.disease_counter}'
            self.disease_counter += 1
        elif node_type == 'Symptom':
            node_id = f'S{self.symptom_counter}'
            self.symptom_counter += 1
        elif node_type == 'Cause':
            node_id = f'C{self.cause_counter}'
            self.cause_counter += 1
        elif node_type == 'Treatment':
            node_id = f'T{self.treatment_counter}'
            self.treatment_counter += 1
        
        self.nodes_data.append({
            'id:ID': node_id,
            'label:string': label.strip(),
            'type:string': node_type
        })
        
        self.entity_to_id[entity_key] = node_id
        
        return node_id
    
    def _add_edge(self, start_id: str, end_id: str, relationship_type: str):
        self.edges_data.append({
            ':START_ID': start_id,
            ':END_ID': end_id,
            ':TYPE': relationship_type
        })


if __name__ == "__main__":
    extractor = MedicalDataExtractor()
    nodes_file, edges_file = extractor.extract_from_csv("src/data/medical_data.csv")