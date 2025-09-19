import re
import random
import sqlite3
import logging
import json
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import PyPDF2
import pytesseract
from PIL import Image
import io
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# New imports for multilingual and TTS support
from deep_translator import GoogleTranslator
import pyttsx3
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk, messagebox
import speech_recognition as sr

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("chatbot.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("CampusChatbot")

class DatabaseManager:
    """Manages database operations for the chatbot"""
    
    def __init__(self, db_path: str = "campus_chatbot.db"):
        self.db_path = db_path
        self.init_db()
    
    def init_db(self):
        """Initialize database tables"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Create table for scraped content
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS website_content (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    title TEXT,
                    content TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(url)
                )
            ''')
            
            # Create table for PDF content
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS pdf_content (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    filename TEXT,
                    content TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(url)
                )
            ''')
            
            # Create table for image content (OCR results)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS image_content (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    filename TEXT,
                    content TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(url)
                )
            ''')
            
            # Create table for conversation history - with proper columns
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    user_query TEXT,
                    bot_response TEXT,
                    confidence REAL,
                    input_language TEXT,
                    output_language TEXT
                )
            ''')
            
            conn.commit()
    
    def store_website_content(self, url: str, title: str, content: str):
        """Store or update website content in database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO website_content (url, title, content, last_updated)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ''', (url, title, content))
            conn.commit()
    
    def store_pdf_content(self, url: str, filename: str, content: str):
        """Store or update PDF content in database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO pdf_content (url, filename, content, last_updated)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ''', (url, filename, content))
            conn.commit()
    
    def store_image_content(self, url: str, filename: str, content: str):
        """Store or update image OCR content in database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO image_content (url, filename, content, last_updated)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ''', (url, filename, content))
            conn.commit()
    
    def store_conversation(self, user_query: str, bot_response: str, confidence: float, 
                          input_lang: str, output_lang: str):
        """Store conversation history"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO conversation_history (user_query, bot_response, confidence, input_language, output_language)
                VALUES (?, ?, ?, ?, ?)
            ''', (user_query, bot_response, confidence, input_lang, output_lang))
            conn.commit()
    
    def get_all_content(self) -> List[Dict]:
        """Retrieve all content from database for search"""
        all_content = []
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get website content
            cursor.execute("SELECT url, title, content FROM website_content")
            for row in cursor.fetchall():
                all_content.append({
                    'source': 'website',
                    'url': row[0],
                    'title': row[1],
                    'content': row[2]
                })
            
            # Get PDF content
            cursor.execute("SELECT url, filename, content FROM pdf_content")
            for row in cursor.fetchall():
                all_content.append({
                    'source': 'pdf',
                    'url': row[0],
                    'title': row[1],
                    'content': row[2]
                })
            
            # Get image content
            cursor.execute("SELECT url, filename, content FROM image_content")
            for row in cursor.fetchall():
                all_content.append({
                    'source': 'image',
                    'url': row[0],
                    'title': row[1],
                    'content': row[2]
                })
        
        return all_content

class WebScraper:
    """Handles web scraping operations"""
    
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
    
    def is_same_domain(self, url: str) -> bool:
        """Check if URL belongs to the same domain as base URL"""
        base_domain = urlparse(self.base_url).netloc
        url_domain = urlparse(url).netloc
        return base_domain == url_domain
    
    def scrape_page(self, url: str) -> Optional[Tuple[str, str]]:
        """Scrape a single web page"""
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
                element.decompose()
            
            title = soup.title.string if soup.title else "No Title"
            content = soup.get_text(separator=' ', strip=True)
            
            # Clean up content
            content = re.sub(r'\s+', ' ', content)
            
            return title, content
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return None
    
    def find_pdf_links(self, url: str) -> List[str]:
        """Find all PDF links on a page"""
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            pdf_links = []
            
            for link in soup.find_all('a', href=True):
                href = link['href']
                if href.lower().endswith('.pdf'):
                    full_url = urljoin(url, href)
                    if self.is_same_domain(full_url):
                        pdf_links.append(full_url)
            
            return pdf_links
        except Exception as e:
            logger.error(f"Error finding PDF links on {url}: {e}")
            return []
    
    def find_image_links(self, url: str) -> List[str]:
        """Find all image links on a page that might contain text"""
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            image_links = []
            
            for img in soup.find_all('img', src=True):
                src = img['src']
                # Focus on images that might contain text
                if any(keyword in src.lower() for keyword in ['notice', 'announcement', 'circular', 'schedule', 'poster']):
                    full_url = urljoin(url, src)
                    if self.is_same_domain(full_url):
                        image_links.append(full_url)
            
            return image_links
        except Exception as e:
            logger.error(f"Error finding image links on {url}: {e}")
            return []

class DocumentProcessor:
    """Processes various document types"""
    
    @staticmethod
    def extract_text_from_pdf(url: str) -> Optional[str]:
        """Extract text from a PDF file"""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            with io.BytesIO(response.content) as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                text = ""
                
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                
                return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF {url}: {e}")
            return None
    
    @staticmethod
    def extract_text_from_image(url: str) -> Optional[str]:
        """Extract text from an image using OCR"""
        try:
            # Check if tesseract is available
            try:
                pytesseract.get_tesseract_version()
            except:
                logger.warning("Tesseract OCR not available. Skipping image processing.")
                return None
                
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            image = Image.open(io.BytesIO(response.content))
            text = pytesseract.image_to_string(image)
            
            return text
        except Exception as e:
            logger.error(f"Error extracting text from image {url}: {e}")
            return None

class LanguageProcessor:
    """Handles multilingual translation and language detection"""
    
    def __init__(self):
        # Language code mapping
        self.language_map = {
            'english': 'en',
            'hindi': 'hi',
            'marathi': 'mr',
            'gujarati': 'gu',
            'bengali': 'bn',
            'tamil': 'ta',
            'telugu': 'te',
            'kannada': 'kn',
            'malayalam': 'ml',
            'punjabi': 'pa'
        }
        
        # Reverse mapping for display
        self.reverse_language_map = {v: k for k, v in self.language_map.items()}
    
    def detect_language(self, text: str) -> str:
        """Detect the language of the input text"""
        try:
            # Simple keyword-based detection for Indian languages
            text_lower = text.lower()
            
            # Check for Hindi characters
            if re.search(r'[\u0900-\u097F]', text):
                return 'hi'
            
            # Check for Gujarati characters
            if re.search(r'[\u0A80-\u0AFF]', text):
                return 'gu'
                
            # Check for Marathi characters (shares Devanagari with Hindi)
            # We'll use some Marathi-specific words for detection
            marathi_words = ['आहे', 'मराठी', 'महाराष्ट्र', 'छान', 'बरं']
            if any(word in text_lower for word in marathi_words):
                return 'mr'
                
            # Default to English if no Indian script detected
            return 'en'
        except Exception as e:
            logger.error(f"Error detecting language: {e}")
            return 'en'
    
    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate text from source language to target language"""
        if source_lang == target_lang:
            return text
            
        try:
            translated = GoogleTranslator(source=source_lang, target=target_lang).translate(text)
            return translated
        except Exception as e:
            logger.error(f"Error translating text: {e}")
            return text
    
    def get_language_name(self, code: str) -> str:
        """Get language name from code"""
        return self.reverse_language_map.get(code, 'english')

class NLProcessor:
    """Handles natural language processing tasks"""
    
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy English model not found. Using simpler text processing.")
            self.nlp = None
        
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.documents = []
        self.document_metadata = []
        self.tfidf_matrix = None
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for NLP tasks"""
        if self.nlp:
            doc = self.nlp(text.lower())
            tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct and not token.is_space]
            return " ".join(tokens)
        else:
            # Fallback simple text processing
            text = text.lower()
            # Remove punctuation
            text = re.sub(r'[^\w\s]', ' ', text)
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text)
            return text.strip()
    
    def build_knowledge_base(self, documents: List[Dict]):
        """Build a searchable knowledge base from documents"""
        self.documents = []
        self.document_metadata = []
        
        for doc in documents:
            processed_text = self.preprocess_text(doc['content'])
            self.documents.append(processed_text)
            self.document_metadata.append(doc)
        
        if self.documents:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.documents)
    
    def find_best_match(self, query: str, top_n: int = 3) -> List[Tuple[Dict, float]]:
        """Find the best matching documents for a query"""
        if not self.documents or self.tfidf_matrix is None:
            return []
        
        processed_query = self.preprocess_text(query)
        query_vector = self.vectorizer.transform([processed_query])
        
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        top_indices = similarities.argsort()[-top_n:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                results.append((self.document_metadata[idx], similarities[idx]))
        
        return results

class TextToSpeech:
    """Handles text-to-speech functionality"""
    
    def __init__(self):
        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)  # Speed percent
            self.engine.setProperty('volume', 0.9)  # Volume 0-1
            
            # Get available voices
            self.voices = self.engine.getProperty('voices')
        except Exception as e:
            logger.error(f"Error initializing TTS: {e}")
            self.engine = None
        
    def speak(self, text: str, language: str = 'en'):
        """Convert text to speech in the specified language"""
        if not self.engine:
            logger.warning("TTS engine not available")
            return
            
        try:
            # Set voice based on language
            if language == 'hi':  # Hindi
                # Try to find a Hindi voice
                for voice in self.voices:
                    if 'hindi' in voice.name.lower() or 'india' in voice.name.lower():
                        self.engine.setProperty('voice', voice.id)
                        break
            elif language == 'mr':  # Marathi
                # Try to find a Marathi voice (might not be available)
                for voice in self.voices:
                    if 'india' in voice.name.lower():
                        self.engine.setProperty('voice', voice.id)
                        break
            elif language == 'gu':  # Gujarati
                # Try to find a Gujarati voice (might not be available)
                for voice in self.voices:
                    if 'india' in voice.name.lower():
                        self.engine.setProperty('voice', voice.id)
                        break
            
            # Speak the text
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            logger.error(f"Error in text-to-speech: {e}")

class SpeechRecognizer:
    """Handles speech recognition functionality"""
    
    def __init__(self):
        try:
            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone()
            
            # Adjust for ambient noise
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source)
        except Exception as e:
            logger.error(f"Error initializing speech recognition: {e}")
            self.recognizer = None
            self.microphone = None
    
    def listen(self) -> Optional[str]:
        """Listen to microphone input and return recognized text"""
        if not self.recognizer or not self.microphone:
            return None
            
        try:
            with self.microphone as source:
                print("Listening...")
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=10)
            
            text = self.recognizer.recognize_google(audio)
            return text
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            return None
        except Exception as e:
            logger.error(f"Error in speech recognition: {e}")
            return None

class CampusChatbot:
    """Main chatbot class"""
    
    def __init__(self, website_url: str):
        self.name = "KJSIT Campus Assist"
        self.website_url = website_url
        self.db_manager = DatabaseManager()
        self.web_scraper = WebScraper(website_url)
        self.doc_processor = DocumentProcessor()
        self.nl_processor = NLProcessor()
        self.lang_processor = LanguageProcessor()
        self.tts = TextToSpeech()
        self.speech_recognizer = SpeechRecognizer()
        self.is_initialized = False
        
        # Initialize with some common responses and fallback content
        self.common_responses = {
            "greeting": [
                "Hello! I'm {name}, how can I assist you today?",
                "Hi there! I'm {name}, your KJSIT campus assistant. What can I help you with?",
                "Welcome! I'm {name}, ready to answer your KJSIT campus queries."
            ],
            "farewell": [
                "Thank you for using KJSIT Campus Assist. Have a great day!",
                "Goodbye! Feel free to come back if you have more questions.",
                "See you again! Remember I'm here to help with campus information."
            ],
            "no_answer": [
                "I'm sorry, I couldn't find specific information about that on the KJSIT website. Please contact the administration office for more details.",
                "I don't have information about that yet. You might want to check the official notice board or contact the relevant department.",
                "That's a good question, but I don't have the answer right now. Please try rephrasing or ask about something else."
            ]
        }
        
        # Fallback content for KJSIT
        self.fallback_content = [
            {
                'source': 'fallback',
                'url': 'https://kjsit.somaiya.edu.in',
                'title': 'KJ Somaiya Institute of Technology',
                'content': '''
                K J Somaiya Institute of Technology (KJSIT) is a private engineering college located in Mumbai, Maharashtra, India.
                It is part of the Somaiya Vidyavihar University. The institute offers undergraduate and postgraduate programs in engineering.
                
                Academic Programs: B.Tech in Computer Engineering, Information Technology, Electronics and Telecommunication Engineering, 
                Mechanical Engineering, and Artificial Intelligence & Data Science.
                
                Contact Information:
                Address: Somaiya Ayurvihar Complex, Eastern Express Highway, Near Everard Nagar, Sion East, Mumbai, Maharashtra 400022
                Phone: 022 21025900 / 022 21025901
                Email: kjsit@somaiya.edu
                
                Important Dates:
                - Academic year begins in June/July
                - Semester exams are typically in November and April
                - Fee payment deadlines are usually at the beginning of each semester
                
                Facilities: Library, Laboratories, Hostels, Sports facilities, Cafeteria
                '''
            },
            {
                'source': 'fallback',
                'url': 'https://kjsit.somaiya.edu.in/admissions',
                'title': 'Admissions at KJSIT',
                'content': '''
                Admissions to KJSIT are based on MHT-CET or JEE Main scores for undergraduate programs.
                For postgraduate programs, admissions are based on GATE scores.
                
                The admission process typically begins in May-June each year.
                Application forms are available online on the official website.
                
                Required documents for admission:
                - 10th and 12th mark sheets
                - MHT-CET/JEE Main score card
                - Transfer certificate
                - Migration certificate (if applicable)
                - Aadhar card
                - Passport size photographs
                
                Fee Structure:
                - Tuition fees vary by program but are typically around ₹2-3 lakhs per year
                - Hostel fees are additional and vary based on accommodation type
                '''
            },
            {
                'source': 'fallback',
                'url': 'https://kjsit.somaiya.edu.in/placements',
                'title': 'Placements at KJSIT',
                'content': '''
                KJSIT has a dedicated Training and Placement Cell that facilitates campus placements.
                Many reputed companies visit the campus for recruitment.
                
                Placement Statistics:
                - Average package: ₹6-8 LPA
                - Highest package: ₹15-20 LPA
                - Placement rate: 80-90% for eligible students
                
                Top Recruiters: TCS, Infosys, Wipro, Capgemini, Accenture, IBM, Tech Mahindra, L&T, etc.
                
                The placement process typically begins in the final year of study.
                Students are advised to maintain a good academic record and develop relevant skills.
                '''
            }
        ]
    
    def initialize(self):
        """Initialize the chatbot by scraping the website and processing documents"""
        logger.info("Initializing chatbot...")
        
        # Scrape the main website
        main_content = self.web_scraper.scrape_page(self.website_url)
        if main_content:
            title, content = main_content
            self.db_manager.store_website_content(self.website_url, title, content)
            logger.info(f"Successfully scraped main page: {title}")
        else:
            logger.warning("Failed to scrape main page, using fallback content")
        
        # Find and process PDFs
        pdf_links = self.web_scraper.find_pdf_links(self.website_url)
        logger.info(f"Found {len(pdf_links)} PDF links")
        
        for pdf_url in pdf_links[:5]:  # Limit to 5 PDFs for demo
            pdf_text = self.doc_processor.extract_text_from_pdf(pdf_url)
            if pdf_text:
                filename = pdf_url.split('/')[-1]
                self.db_manager.store_pdf_content(pdf_url, filename, pdf_text)
                logger.info(f"Processed PDF: {filename}")
        
        # Find and process images with text
        image_links = self.web_scraper.find_image_links(self.website_url)
        logger.info(f"Found {len(image_links)} image links")
        
        for image_url in image_links[:3]:  # Limit to 3 images for demo
            image_text = self.doc_processor.extract_text_from_image(image_url)
            if image_text:
                filename = image_url.split('/')[-1]
                self.db_manager.store_image_content(image_url, filename, image_text)
                logger.info(f"Processed image: {filename}")
        
        # Build knowledge base from all content
        all_content = self.db_manager.get_all_content()
        
        # If no content was scraped, use fallback content
        if not all_content:
            logger.info("Using fallback content for knowledge base")
            for item in self.fallback_content:
                self.db_manager.store_website_content(item['url'], item['title'], item['content'])
            all_content = self.fallback_content
        
        self.nl_processor.build_knowledge_base(all_content)
        
        self.is_initialized = True
        logger.info("Chatbot initialization complete")
    
    def process_query(self, query: str, output_lang: str = 'en') -> Tuple[str, float]:
        """Process a user query and return a response with confidence score"""
        if not self.is_initialized:
            self.initialize()
        
        # Detect input language
        input_lang = self.lang_processor.detect_language(query)
        
        # Translate query to English for processing if needed
        if input_lang != 'en':
            query_en = self.lang_processor.translate_text(query, input_lang, 'en')
        else:
            query_en = query
        
        # Check for greetings
        if any(word in query_en.lower() for word in ['hello', 'hi', 'hey', 'greetings']):
            response = random.choice(self.common_responses["greeting"]).format(name=self.name)
            confidence = 1.0
        
        # Check for farewells
        elif any(word in query_en.lower() for word in ['bye', 'goodbye', 'exit', 'quit']):
            response = random.choice(self.common_responses["farewell"])
            confidence = 1.0
        
        else:
            # Check for specific common queries
            specific_responses = self._check_specific_queries(query_en)
            if specific_responses:
                response, confidence = specific_responses
            else:
                # Search for relevant information
                results = self.nl_processor.find_best_match(query_en)
                
                if results:
                    best_match, confidence = results[0]
                    response = f"I found this information from {best_match['source']}:\n\n"
                    response += self._summarize_content(best_match['content'], query_en)
                else:
                    response = random.choice(self.common_responses["no_answer"])
                    confidence = 0.0
        
        # Translate response to the requested language if needed
        if output_lang != 'en':
            response = self.lang_processor.translate_text(response, 'en', output_lang)
        
        # Store conversation with language information
        self.db_manager.store_conversation(query, response, confidence, 
                                         self.lang_processor.get_language_name(input_lang),
                                         self.lang_processor.get_language_name(output_lang))
        
        return response, confidence
    
    def _check_specific_queries(self, query: str) -> Optional[Tuple[str, float]]:
        """Check for specific common queries and return appropriate responses"""
        query_lower = query.lower()
        
        # Contact information
        if any(word in query_lower for word in ['contact', 'phone', 'email', 'address']):
            return "You can contact KJSIT at:\nPhone: 022 21025900 / 022 21025901\nEmail: kjsit@somaiya.edu\nAddress: Somaiya Ayurvihar Complex, Eastern Express Highway, Near Everard Nagar, Sion East, Mumbai, Maharashtra 400022", 0.9
        
        # Fee information
        if any(word in query_lower for word in ['fee', 'fees', 'payment', 'tuition']):
            return "The tuition fees at KJSIT are typically around ₹2-3 lakhs per year, varying by program. Hostel fees are additional. For exact fee structure and payment deadlines, please check the official website or contact the administration office.", 0.8
        
        # Admission information
        if any(word in query_lower for word in ['admission', 'admit', 'apply', 'application']):
            return "Admissions to KJSIT are based on MHT-CET or JEE Main scores. The admission process typically begins in May-June each year. Application forms are available online on the official website.", 0.85
        
        # Placement information
        if any(word in query_lower for word in ['placement', 'job', 'recruitment', 'company']):
            return "KJSIT has a good placement record with average packages of ₹6-8 LPA and highest packages reaching ₹15-20 LPA. Top recruiters include TCS, Infosys, Wipro, Capgemini, and Accenture.", 0.85
        
        return None
    
    def _summarize_content(self, content: str, query: str, max_length: int = 300) -> str:
        """Extract the most relevant parts of the content based on the query"""
        # Simple approach: find sentences containing query words
        sentences = re.split(r'[.!?]', content)
        relevant_sentences = []
        
        query_words = set(word.lower() for word in query.split())
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(word in sentence_lower for word in query_words):
                relevant_sentences.append(sentence.strip())
                
                if len(' '.join(relevant_sentences)) > max_length:
                    break
        
        if relevant_sentences:
            return ' '.join(relevant_sentences)
        else:
            # Fallback: return the beginning of the content
            return content[:max_length] + "..." if len(content) > max_length else content

class ChatbotGUI:
    """GUI for the campus chatbot"""
    
    def __init__(self, chatbot: CampusChatbot):
        self.chatbot = chatbot
        self.root = tk.Tk()
        self.root.title("KJSIT Campus Assist - Multilingual Chatbot")
        self.root.geometry("800x600")
        self.root.configure(bg="#f0f0f0")
        
        # Language selection
        self.input_lang = tk.StringVar(value="auto")
        self.output_lang = tk.StringVar(value="english")
        
        self.setup_gui()
        
    def setup_gui(self):
        """Setup the GUI components"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="KJSIT Campus Assist", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=10)
        
        # Language selection frame
        lang_frame = ttk.LabelFrame(main_frame, text="Language Settings", padding=5)
        lang_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(lang_frame, text="Input Language:").grid(row=0, column=0, padx=5)
        input_lang_combo = ttk.Combobox(lang_frame, textvariable=self.input_lang, 
                                       values=["auto", "english", "hindi", "marathi", "gujarati"],
                                       state="readonly", width=10)
        input_lang_combo.grid(row=0, column=1, padx=5)
        
        ttk.Label(lang_frame, text="Output Language:").grid(row=0, column=2, padx=5)
        output_lang_combo = ttk.Combobox(lang_frame, textvariable=self.output_lang, 
                                        values=["english", "hindi", "marathi", "gujarati"],
                                        state="readonly", width=10)
        output_lang_combo.grid(row=0, column=3, padx=5)
        
        # Chat display
        chat_frame = ttk.LabelFrame(main_frame, text="Conversation", padding=5)
        chat_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=1)
        
        self.chat_display = scrolledtext.ScrolledText(chat_frame, wrap=tk.WORD, width=70, height=20)
        self.chat_display.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.chat_display.configure(state=tk.DISABLED)
        
        # Input frame
        input_frame = ttk.Frame(main_frame)
        input_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        input_frame.columnconfigure(0, weight=1)
        
        self.user_input = ttk.Entry(input_frame)
        self.user_input.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=5)
        self.user_input.bind("<Return>", lambda event: self.send_message())
        
        # Buttons
        ttk.Button(input_frame, text="Send", command=self.send_message).grid(row=0, column=1, padx=5)
        ttk.Button(input_frame, text="Speak", command=self.speak_input).grid(row=0, column=2, padx=5)
        ttk.Button(input_frame, text="Listen", command=self.listen_input).grid(row=0, column=3, padx=5)
        ttk.Button(main_frame, text="Clear Chat", command=self.clear_chat).grid(row=4, column=0, pady=5)
        ttk.Button(main_frame, text="Speak Response", command=self.speak_response).grid(row=4, column=1, pady=5)
        ttk.Button(main_frame, text="Exit", command=self.root.quit).grid(row=4, column=2, pady=5)
        
        # Add welcome message
        self.add_message("Bot", "Welcome to KJSIT Campus Assist! How can I help you today?")
        
    def add_message(self, sender: str, message: str):
        """Add a message to the chat display"""
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"{sender}: {message}\n\n")
        self.chat_display.configure(state=tk.DISABLED)
        self.chat_display.see(tk.END)
    
    def send_message(self):
        """Send a message from the user input"""
        message = self.user_input.get().strip()
        if not message:
            return
        
        self.add_message("You", message)
        self.user_input.delete(0, tk.END)
        
        # Process the message in a separate thread to prevent GUI freezing
        threading.Thread(target=self.process_message, args=(message,), daemon=True).start()
    
    def process_message(self, message: str):
        """Process the user message and get a response"""
        # Get output language code
        output_lang_code = self.chatbot.lang_processor.language_map.get(self.output_lang.get(), 'en')
        
        # Process the query
        response, confidence = self.chatbot.process_query(message, output_lang_code)
        
        # Display the response
        self.root.after(0, self.add_message, "Bot", response)
        self.root.after(0, self.add_message, "Bot", f"[Confidence: {confidence:.2f}]")
    
    def speak_input(self):
        """Convert text input to speech"""
        message = self.user_input.get().strip()
        if not message:
            return
        
        # Detect language of input
        lang_code = self.chatbot.lang_processor.detect_language(message)
        threading.Thread(target=self.chatbot.tts.speak, args=(message, lang_code), daemon=True).start()
    
    def listen_input(self):
        """Listen to user speech and convert to text"""
        threading.Thread(target=self._listen_thread, daemon=True).start()
    
    def _listen_thread(self):
        """Thread for speech recognition"""
        text = self.chatbot.speech_recognizer.listen()
        if text:
            self.root.after(0, self.user_input.delete, 0, tk.END)
            self.root.after(0, self.user_input.insert, 0, text)
    
    def speak_response(self):
        """Speak the last bot response"""
        # Get the last bot message from the chat display
        self.chat_display.configure(state=tk.NORMAL)
        content = self.chat_display.get("1.0", tk.END)
        self.chat_display.configure(state=tk.DISABLED)
        
        # Find the last bot message
        lines = content.split('\n')
        bot_messages = []
        for i, line in enumerate(lines):
            if line.startswith('Bot:'):
                bot_messages.append(' '.join(line.split(':')[1:]).strip())
        
        if bot_messages:
            last_message = bot_messages[-1]
            if not last_message.startswith('[Confidence:'):
                # Get output language code
                output_lang_code = self.chatbot.lang_processor.language_map.get(self.output_lang.get(), 'en')
                threading.Thread(target=self.chatbot.tts.speak, args=(last_message, output_lang_code), daemon=True).start()
    
    def clear_chat(self):
        """Clear the chat display"""
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.configure(state=tk.DISABLED)
        self.add_message("Bot", "Chat cleared. How can I help you?")
    
    def run(self):
        """Run the GUI application"""
        self.root.mainloop()

def main():
    """Main function to run the chatbot"""
    website_url = "https://kjsit.somaiya.edu.in"
    
    chatbot = CampusChatbot(website_url)
    
    # Run with GUI
    gui = ChatbotGUI(chatbot)
    gui.run()

if __name__ == "__main__":
    main()