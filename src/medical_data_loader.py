import requests
from bs4 import BeautifulSoup
import time
from urllib.parse import urljoin
import os
import dotenv
import pandas as pd
from typing import List
from pydantic import BaseModel, Field
from langchain_openai import AzureChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
import json

load_dotenv()

# Pydantic model for structured medical data
class MedicalData(BaseModel):
    disease: str = Field(description="Name of the medical condition or disease")
    symptoms: List[str] = Field(description="List of symptoms associated with the condition")
    causes: List[str] = Field(description="List of causes or risk factors for the condition")
    treatments: List[str] = Field(description="List of treatments, medications, or management approaches")

class MedicalDataLoader:
    def __init__(self, azure_endpoint: str = None, api_key: str = None, deployment_name: str = None, api_version: str = "2024-02-15-preview"):
        """
        Enhanced DataLoader with medical data extraction capabilities
        
        Args:
            azure_endpoint: Azure OpenAI endpoint (optional, only needed for medical extraction)
            api_key: Azure OpenAI API key (optional, only needed for medical extraction)
            deployment_name: Deployed model name (optional, only needed for medical extraction)
            api_version: API version to use
        """
        self.data = []
        self.medical_data = []
        self.failed_urls = []
        self.failed_extractions = []
        
        # Initialize Azure OpenAI if credentials provided
        if azure_endpoint and api_key and deployment_name:
            self.llm = AzureChatOpenAI(
                azure_endpoint=azure_endpoint,
                api_key=api_key,
                azure_deployment=deployment_name,
                api_version=api_version,
                temperature=0.1
            )
            
            self.parser = PydanticOutputParser(pydantic_object=MedicalData)
            
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a medical information extraction expert. Extract structured information about symptoms, causes, and treatments from NHS medical content.

Rules:
- Extract only factual information explicitly mentioned in the text
- For symptoms: Include physical signs, sensations, and observable conditions
- For causes: Include risk factors, triggers, and underlying causes  
- For treatments: Include medications, therapies, lifestyle changes, and medical procedures
- Use clear, concise language
- If information is not available for a category, return an empty list
- Do not make assumptions or add information not in the source text

{format_instructions}"""),
                ("human", """Extract medical information from the following NHS content about {disease_name}:

Content:
{content}

Please extract and structure the symptoms, causes, and treatments mentioned in this text.""")
            ])
        else:
            self.llm = None
            print("Azure OpenAI not configured - medical extraction will be unavailable")

    def find_condition_urls(self):
        """Search NHS conditions page for condition URLs"""
        base_url = "https://www.nhs.uk"
        search_url = "https://www.nhs.uk/conditions/"
        condition_links = set()
        
        try:
            print(f"Searching: {search_url}")
            response = requests.get(search_url, timeout=10)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                for link in soup.find_all('a', href=True):
                    href = link['href']
                    
                    if (href.startswith('/conditions/') and 
                        not href.endswith('/conditions/') and
                        not href.endswith('#') and
                        '#' not in href and
                        '?' not in href and
                        len(href.split('/')) >= 3):
                        
                        clean_href = href.rstrip('/')
                        full_url = urljoin(base_url, clean_href)
                        condition_links.add(full_url)
                        
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error with {search_url}: {e}")
        
        urls = sorted(list(condition_links))
        print(f"Found {len(urls)} condition URLs")
        return urls

    def extract_condition_name(self, url):
        """Extract condition name from URL"""
        parts = url.rstrip('/').split('/')
        if len(parts) >= 2 and 'conditions' in parts:
            condition_idx = parts.index('conditions')
            if condition_idx + 1 < len(parts):
                condition_name = parts[condition_idx + 1]
                return condition_name.replace('-', ' ').title()
        return "Unknown Condition"
    
    def extract_content(self, url):
        """Extract readable content from NHS page"""

        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        for script in soup(["script", "style", "nav", "header", "footer"]):
            script.decompose()

        main_content = soup.find('main') or soup.find('article')
        
        if main_content:
            text = main_content.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            return text.strip()
            
    def scrape_urls(self, urls, max_urls=None, delay=1.0):
        """Scrape content from URLs"""
        urls_to_process = urls[:max_urls] if max_urls else urls
        
        for i, url in enumerate(urls_to_process, 1):
            print(f"Processing {i}/{len(urls_to_process)}: {url}")
            
            try:
                condition_name = self.extract_condition_name(url)
                content = self.extract_content(url)
                
                if not content.startswith("Error") and content != "Could not find main content":
                    self.data.append({
                        'condition': condition_name,
                        'content': content,
                        'url': url
                    })
                    print(f"Successfully scraped: {condition_name}")
                else:
                    self.failed_urls.append(url)
                    print(f"Failed to scrape: {url}")
                
            except Exception as e:
                self.failed_urls.append(url)
                print(f"Error with {url}: {str(e)}")
            
            time.sleep(delay)
            
            # Progress update every 50 URLs
            if i % 50 == 0:
                print(f"Progress: {i}/{len(urls_to_process)} completed. Success: {len(self.data)}, Failed: {len(self.failed_urls)}")
        
        return self.data

    def extract_medical_data(self):
        """Extract structured medical data from scraped content using Azure OpenAI"""      
        for i, item in enumerate(self.data, 1):
            condition = item['condition']
            content = item['content']
            
            print(f"Extracting {i}/{len(self.data)}: {condition}")
            
            try:
                formatted_prompt = self.prompt.format_messages(
                    disease_name=condition,
                    content=content,
                    format_instructions=self.parser.get_format_instructions()
                )
                
                # Get response from Azure OpenAI
                response = self.llm.invoke(formatted_prompt)
                
                # Parse response
                medical_data = self.parser.parse(response.content)
                medical_data.disease = condition
                
                self.medical_data.append(medical_data)
                time.sleep(0.5)  
                
            except Exception as e:
                self.failed_extractions.append({
                    'condition': condition,
                    'error': str(e),
                    'url': item['url']
                })
                
                # Create fallback empty data
                fallback_data = MedicalData(
                    disease=condition,
                    symptoms=[],
                    causes=[],
                    treatments=[]
                )
                self.medical_data.append(fallback_data)
        
        return self.medical_data

    def run_complete_pipeline(self, max_urls=None, scrape_delay=1.0):
        """Run complete pipeline: find URLs -> scrape -> extract medical data"""
        # Find URLs
        urls = self.find_condition_urls()
        if not urls:
            print("No URLs found. Exiting.")
            return
        
        # Scrape content
        self.scrape_urls(urls, max_urls=max_urls, delay=scrape_delay)
        if not self.data:
            print("No content scraped. Exiting.")
            return
        
        # Extract medical data 
        if self.llm:
            self.extract_medical_data()
    
        return self.medical_data if self.llm else self.data

    def save_to_csv(self, filename='nhs_conditions_data.csv'):
        """Save scraped data to CSV"""
        if not self.data:
            print("No data to save!")
            return
        
        df = pd.DataFrame(self.data)
        df.to_csv(filename, index=False)
        print(f"Data saved to {filename}")
        print(f"Saved {len(df)} rows with columns: {list(df.columns)}")

    def save_medical_data(self, json_filename='medical_data.json', csv_filename='medical_data.csv'):
        """Save medical data to JSON and CSV"""
        if not self.medical_data:
            print("No medical data to save!")
            return
        
        # Save to CSV
        df_rows = []
        for item in self.medical_data:
            df_rows.append({
                'disease': item.disease,
                'symptoms': ', '.join(item.symptoms) if item.symptoms else '',
                'causes': ', '.join(item.causes) if item.causes else '',
                'treatments': ', '.join(item.treatments) if item.treatments else ''
            })
        
        df = pd.DataFrame(df_rows)
        df.to_csv(csv_filename, index=False)
        print(f"Medical data CSV saved to {csv_filename}")


if __name__ == "__main__":
   
    AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
    API_KEY = os.getenv("OPENAI_API_KEY")
    DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    
    medical_loader = MedicalDataLoader(
        azure_endpoint=AZURE_ENDPOINT,
        api_key=API_KEY,
        deployment_name=DEPLOYMENT_NAME
    )
    
    medical_data = medical_loader.run_complete_pipeline()
    medical_loader.save_medical_data("src/data/medical_data.csv")