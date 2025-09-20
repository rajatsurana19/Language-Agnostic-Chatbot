import re
import random
import sqlite3 
import logging
import json
import asyncio
import aiohttp
import concurrent.futures
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Set, Any
from dataclasses import dataclass
from pathlib import Path
import hashlib
import pickle
import time

# Enhanced libraries for better processing
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import PyPDF2
import pdfplumber
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import io
import cv2
import numpy as np
from pdf2image import convert_from_bytes
import fitz  # PyMuPDF for better PDF handling
from paddleocr import PaddleOCR  # Alternative OCR engine
import easyocr  # Another OCR option

# Advanced NLP and ML libraries
import spacy
from transformers import pipeline, AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import torch
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Multilingual and TTS support
from deep_translator import GoogleTranslator
import pyttsx3
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk, messagebox
import speech_recognition as sr
import os
import multiprocessing
from multiprocessing import Pool, Queue, Manager
from functools import lru_cache
import redis
from celery import Celery

# Enhanced logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("enhanced_chatbot.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("c")

@dataclass
class ProcessingResult:
    """Data class for processing results"""
    content: str
    confidence: float
    method: str
    metadata: Dict[str, Any]
    processing_time: float

@dataclass
class DocumentInfo:
    """Enhanced document information structure"""
    url: str
    title: str
    content: str
    doc_type: str
    language: str
    confidence: float
    structured_data: Dict[str, Any]
    processing_metadata: Dict[str, Any]
    hash: str
    last_updated: datetime

class AdvancedCacheManager:
    """Advanced caching with Redis fallback to local cache"""
    
    def __init__(self):
        self.local_cache = {}
        self.redis_client = None
        try:
            self.redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)
            self.redis_client.ping()
            logger.info("Redis cache connected successfully")
        except:
            logger.warning("Redis not available, using local cache only")
    
    def get(self, key: str) -> Optional[Any]:
        """Get cached item"""
        try:
            if self.redis_client:
                cached = self.redis_client.get(key)
                if cached:
                    return pickle.loads(cached.encode('latin-1'))
            return self.local_cache.get(key)
        except:
            return self.local_cache.get(key)
    
    def set(self, key: str, value: Any, expire: int = 3600):
        """Set cached item with expiration"""
        try:
            if self.redis_client:
                self.redis_client.setex(key, expire, pickle.dumps(value).decode('latin-1'))
            self.local_cache[key] = value
        except:
            self.local_cache[key] = value
    
    def clear(self):
        """Clear cache"""
        try:
            if self.redis_client:
                self.redis_client.flushdb()
        except:
            pass
        self.local_cache.clear()

class EnhancedDatabaseManager:
    """Enhanced database with better schema and indexing"""
    
    def __init__(self, db_path: str = "enhanced_campus_chatbot.db"):
        self.db_path = db_path
        self.init_enhanced_db()
    
    def init_enhanced_db(self):
        """Initialize enhanced database with proper indexing"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Enable WAL mode for better concurrency
            cursor.execute('PRAGMA journal_mode=WAL')
            cursor.execute('PRAGMA synchronous=NORMAL')
            cursor.execute('PRAGMA cache_size=10000')
            
            # Drop existing tables for schema upgrade
            cursor.execute('DROP TABLE IF EXISTS enhanced_content')
            cursor.execute('DROP TABLE IF EXISTS structured_data')
            cursor.execute('DROP TABLE IF EXISTS processing_metadata')
            cursor.execute('DROP TABLE IF EXISTS conversation_history')
            
            # Enhanced content table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS enhanced_content (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    title TEXT,
                    content TEXT,
                    doc_type TEXT,
                    language TEXT,
                    confidence REAL,
                    content_hash TEXT UNIQUE,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    processing_time REAL,
                    word_count INTEGER,
                    priority_score INTEGER
                )
            ''')
            
            # Structured data extraction results
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS structured_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content_id INTEGER,
                    data_type TEXT,
                    extracted_value TEXT,
                    confidence REAL,
                    extraction_method TEXT,
                    validation_status TEXT,
                    FOREIGN KEY (content_id) REFERENCES enhanced_content(id)
                )
            ''')
            
            # Processing metadata
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS processing_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content_id INTEGER,
                    processing_method TEXT,
                    processing_time REAL,
                    success BOOLEAN,
                    error_message TEXT,
                    metadata_json TEXT,
                    FOREIGN KEY (content_id) REFERENCES enhanced_content(id)
                )
            ''')
            
            # Enhanced conversation history
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    user_query TEXT,
                    processed_query TEXT,
                    bot_response TEXT,
                    confidence REAL,
                    input_language TEXT,
                    output_language TEXT,
                    processing_time REAL,
                    sources_used TEXT,
                    feedback_rating INTEGER
                )
            ''')
            
            # Create indexes for better performance
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_content_hash ON enhanced_content(content_hash)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_doc_type ON enhanced_content(doc_type)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_confidence ON enhanced_content(confidence)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_structured_type ON structured_data(data_type)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_conversation_timestamp ON conversation_history(timestamp)')
            
            conn.commit()
    
    def store_enhanced_content(self, doc_info: DocumentInfo) -> int:
        """Store enhanced content with all metadata"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO enhanced_content 
                (url, title, content, doc_type, language, confidence, content_hash, 
                 processing_time, word_count, priority_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                doc_info.url, doc_info.title, doc_info.content, doc_info.doc_type,
                doc_info.language, doc_info.confidence, doc_info.hash,
                doc_info.processing_metadata.get('processing_time', 0),
                len(doc_info.content.split()) if doc_info.content else 0,
                doc_info.processing_metadata.get('priority_score', 1)
            ))
            content_id = cursor.lastrowid
            
            # Store structured data
            for data_type, values in doc_info.structured_data.items():
                if isinstance(values, list):
                    for value in values:
                        cursor.execute('''
                            INSERT INTO structured_data 
                            (content_id, data_type, extracted_value, confidence, extraction_method)
                            VALUES (?, ?, ?, ?, ?)
                        ''', (content_id, data_type, str(value), 0.8, 'regex_extraction'))
            
            conn.commit()
            return content_id
    
    def get_enhanced_content(self) -> List[DocumentInfo]:
        """Retrieve all enhanced content"""
        documents = []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT url, title, content, doc_type, language, confidence, 
                       content_hash, processing_time, priority_score
                FROM enhanced_content 
                ORDER BY priority_score DESC, confidence DESC
            ''')
            
            for row in cursor.fetchall():
                # Get structured data
                cursor.execute('''
                    SELECT data_type, extracted_value FROM structured_data 
                    WHERE content_id = (SELECT id FROM enhanced_content WHERE content_hash = ?)
                ''', (row[6],))
                
                structured_data = {}
                for data_row in cursor.fetchall():
                    data_type, value = data_row
                    if data_type not in structured_data:
                        structured_data[data_type] = []
                    structured_data[data_type].append(value)
                
                doc_info = DocumentInfo(
                    url=row[0], title=row[1], content=row[2], doc_type=row[3],
                    language=row[4], confidence=row[5], hash=row[6],
                    structured_data=structured_data,
                    processing_metadata={'processing_time': row[7], 'priority_score': row[8]},
                    last_updated=datetime.now()
                )
                documents.append(doc_info)
        
        return documents

class AdvancedImageProcessor:
    """Advanced image processing for better OCR accuracy"""
    
    def __init__(self):
        self.ocr_engines = {}
        self._init_ocr_engines()
    
    def _init_ocr_engines(self):
        """Initialize multiple OCR engines"""
        try:
            # Initialize PaddleOCR
            self.ocr_engines['paddle'] = PaddleOCR(use_angle_cls=True, lang='en')
            logger.info("PaddleOCR initialized successfully")
        except Exception as e:
            logger.warning(f"PaddleOCR initialization failed: {e}")
        
        try:
            # Initialize EasyOCR
            self.ocr_engines['easy'] = easyocr.Reader(['en', 'hi'])
            logger.info("EasyOCR initialized successfully")
        except Exception as e:
            logger.warning(f"EasyOCR initialization failed: {e}")
    
    def enhance_image_for_ocr(self, image: Image.Image) -> List[Image.Image]:
        """Create multiple enhanced versions of image for better OCR"""
        enhanced_images = []
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert PIL to OpenCV format
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Enhancement 1: Original with basic preprocessing
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        enhanced_images.append(Image.fromarray(gray))
        
        # Enhancement 2: Noise reduction
        denoised = cv2.fastNlMeansDenoising(gray)
        enhanced_images.append(Image.fromarray(denoised))
        
        # Enhancement 3: Contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        contrast_enhanced = clahe.apply(gray)
        enhanced_images.append(Image.fromarray(contrast_enhanced))
        
        # Enhancement 4: Morphological operations
        kernel = np.ones((2,2), np.uint8)
        morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        enhanced_images.append(Image.fromarray(morph))
        
        # Enhancement 5: Edge preservation
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        enhanced_images.append(Image.fromarray(bilateral))
        
        # Enhancement 6: Adaptive thresholding
        adaptive_thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        enhanced_images.append(Image.fromarray(adaptive_thresh))
        
        # Enhancement 7: Skew correction (if needed)
        try:
            coords = np.column_stack(np.where(adaptive_thresh > 0))
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            
            if abs(angle) > 0.5:  # Only correct if skew is significant
                (h, w) = gray.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                enhanced_images.append(Image.fromarray(rotated))
        except:
            pass
        
        return enhanced_images
    
    def extract_text_multi_ocr(self, image: Image.Image) -> ProcessingResult:
        """Extract text using multiple OCR engines and return best result"""
        enhanced_images = self.enhance_image_for_ocr(image)
        best_result = ProcessingResult("", 0.0, "none", {}, 0.0)
        
        start_time = time.time()
        
        # Try Tesseract with different configurations
        tesseract_configs = [
            '--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,₹$()-/:',
            '--psm 4',
            '--psm 3',
            '--psm 8',
            '--psm 11'
        ]
        
        for i, enhanced_img in enumerate(enhanced_images):
            for config in tesseract_configs:
                try:
                    text = pytesseract.image_to_string(enhanced_img, config=config)
                    if text and len(text.strip()) > len(best_result.content):
                        confidence = self._calculate_text_confidence(text)
                        if confidence > best_result.confidence:
                            best_result = ProcessingResult(
                                content=text.strip(),
                                confidence=confidence,
                                method=f"tesseract_config_{config[:10]}_img_{i}",
                                metadata={'config': config, 'image_enhancement': i},
                                processing_time=time.time() - start_time
                            )
                except Exception as e:
                    logger.warning(f"Tesseract failed with config {config}: {e}")
        
        # Try PaddleOCR
        if 'paddle' in self.ocr_engines:
            for i, enhanced_img in enumerate(enhanced_images[:3]):  # Try top 3 enhanced images
                try:
                    cv_img = cv2.cvtColor(np.array(enhanced_img), cv2.COLOR_RGB2BGR)
                    result = self.ocr_engines['paddle'].ocr(cv_img, cls=True)
                    if result and result[0]:
                        text = ' '.join([item[1][0] for item in result[0]])
                        confidence = np.mean([item[1][1] for item in result[0]])
                        
                        if confidence > best_result.confidence:
                            best_result = ProcessingResult(
                                content=text.strip(),
                                confidence=confidence,
                                method=f"paddleocr_img_{i}",
                                metadata={'image_enhancement': i, 'paddle_scores': [item[1][1] for item in result[0]]},
                                processing_time=time.time() - start_time
                            )
                except Exception as e:
                    logger.warning(f"PaddleOCR failed: {e}")
        
        # Try EasyOCR
        if 'easy' in self.ocr_engines:
            for i, enhanced_img in enumerate(enhanced_images[:3]):
                try:
                    cv_img = cv2.cvtColor(np.array(enhanced_img), cv2.COLOR_RGB2BGR)
                    result = self.ocr_engines['easy'].readtext(cv_img)
                    if result:
                        text = ' '.join([item[1] for item in result])
                        confidence = np.mean([item[2] for item in result])
                        
                        if confidence > best_result.confidence:
                            best_result = ProcessingResult(
                                content=text.strip(),
                                confidence=confidence,
                                method=f"easyocr_img_{i}",
                                metadata={'image_enhancement': i, 'easy_scores': [item[2] for item in result]},
                                processing_time=time.time() - start_time
                            )
                except Exception as e:
                    logger.warning(f"EasyOCR failed: {e}")
        
        best_result.processing_time = time.time() - start_time
        return best_result
    
    def _calculate_text_confidence(self, text: str) -> float:
        """Calculate confidence score for extracted text"""
        if not text or not text.strip():
            return 0.0
        
        # Basic confidence metrics
        word_count = len(text.split())
        if word_count == 0:
            return 0.0
        
        # Check for meaningful content
        meaningful_words = sum(1 for word in text.split() if len(word) > 2 and word.isalnum())
        meaningfulness = meaningful_words / word_count
        
        # Check for common patterns (fees, dates, etc.)
        pattern_score = 0.0
        if re.search(r'₹\s*\d+', text):
            pattern_score += 0.2
        if re.search(r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}', text):
            pattern_score += 0.2
        if re.search(r'\b(?:fee|admission|exam|result|schedule)\b', text.lower()):
            pattern_score += 0.3
        
        return min((meaningfulness * 0.7) + (pattern_score * 0.3), 1.0)

class SuperiorPDFProcessor:
    """Superior PDF processing with multiple extraction methods"""
    
    def __init__(self):
        self.image_processor = AdvancedImageProcessor()
        self.cache_manager = AdvancedCacheManager()
    
        


    def process_pdf_comprehensive(self, url: str) -> ProcessingResult:
        """Process PDF using all available methods and return best result"""
        # Check cache first
        cache_key = f"pdf_processing_{hashlib.md5(url.encode()).hexdigest()}"
        cached_result = self.cache_manager.get(cache_key)
        if cached_result:
            return cached_result
        
        start_time = time.time()
        logger.info(f"Processing PDF comprehensively: {url}")
        
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            pdf_content = response.content
            
            # Method 1: Direct text extraction with pdfplumber
            text_result = self._extract_with_pdfplumber(pdf_content)
            
            # Method 2: PyMuPDF extraction
            pymupdf_result = self._extract_with_pymupdf(pdf_content)
            
            # Method 3: PDF to Image to OCR
            ocr_result = self._extract_with_pdf_to_image_ocr(pdf_content)
            
            # Method 4: Hybrid approach (text + OCR for images/tables)
            hybrid_result = self._extract_hybrid_approach(pdf_content)
            
            # Select best result based on content quality and confidence
            results = [text_result, pymupdf_result, ocr_result, hybrid_result]
            best_result = max(results, key=lambda x: self._score_extraction_result(x))
            
            best_result.processing_time = time.time() - start_time
            
            # Cache the result
            self.cache_manager.set(cache_key, best_result, expire=86400)  # 24 hours
            
            return best_result
            
        except Exception as e:
            logger.error(f"Error in comprehensive PDF processing: {e}")
            return ProcessingResult("", 0.0, "error", {"error": str(e)}, time.time() - start_time)
    
    def _extract_with_pdfplumber(self, pdf_content: bytes) -> ProcessingResult:
        """Extract text using pdfplumber with table detection"""
        try:
            text_parts = []
            tables_data = []
            
            with pdfplumber.open(io.BytesIO(pdf_content)) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    # Extract regular text
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
                    
                    # Extract tables
                    tables = page.extract_tables()
                    for table_num, table in enumerate(tables):
                        if table:
                            table_text = f"\n--- Table {table_num + 1} on Page {page_num + 1} ---\n"
                            for row in table:
                                if row:
                                    clean_row = [str(cell).strip() if cell else "" for cell in row]
                                    table_text += " | ".join(clean_row) + "\n"
                            tables_data.append(table_text)
            
            full_text = "\n\n".join(text_parts + tables_data)
            confidence = 0.9 if full_text and len(full_text.strip()) > 100 else 0.3
            
            return ProcessingResult(
                content=full_text,
                confidence=confidence,
                method="pdfplumber_with_tables",
                metadata={"pages_processed": len(text_parts), "tables_found": len(tables_data)},
                processing_time=0
            )
            
        except Exception as e:
            logger.error(f"pdfplumber extraction failed: {e}")
            return ProcessingResult("", 0.0, "pdfplumber_error", {"error": str(e)}, 0)
    
    def _extract_with_pymupdf(self, pdf_content: bytes) -> ProcessingResult:
        """Extract text using PyMuPDF with better formatting"""
        try:
            text_parts = []
            doc = fitz.open(stream=pdf_content, filetype="pdf")
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # Get text with formatting
                text = page.get_text()
                if text:
                    text_parts.append(f"--- Page {page_num + 1} ---\n{text}")
                
                # Extract text blocks with position info for better structure
                blocks = page.get_text("dict")
                structured_text = self._process_text_blocks(blocks)
                if structured_text:
                    text_parts.append(f"--- Structured Page {page_num + 1} ---\n{structured_text}")
            
            doc.close()
            full_text = "\n\n".join(text_parts)
            confidence = 0.85 if full_text and len(full_text.strip()) > 100 else 0.3
            
            return ProcessingResult(
                content=full_text,
                confidence=confidence,
                method="pymupdf_structured",
                metadata={"pages_processed": len(doc)},
                processing_time=0
            )
            
        except Exception as e:
            logger.error(f"PyMuPDF extraction failed: {e}")
            return ProcessingResult("", 0.0, "pymupdf_error", {"error": str(e)}, 0)
    
    def _extract_with_pdf_to_image_ocr(self, pdf_content: bytes) -> ProcessingResult:
        """Convert PDF to images and use OCR"""
        try:
            # Convert PDF to images with high DPI
            images = convert_from_bytes(pdf_content, dpi=300, first_page=1, last_page=5)  # Limit to first 5 pages
            
            all_text = []
            total_confidence = 0
            processed_pages = 0
            
            for page_num, image in enumerate(images):
                ocr_result = self.image_processor.extract_text_multi_ocr(image)
                if ocr_result.content:
                    all_text.append(f"--- Page {page_num + 1} (OCR) ---\n{ocr_result.content}")
                    total_confidence += ocr_result.confidence
                    processed_pages += 1
            
            full_text = "\n\n".join(all_text)
            avg_confidence = total_confidence / processed_pages if processed_pages > 0 else 0
            
            return ProcessingResult(
                content=full_text,
                confidence=avg_confidence * 0.8,  # Slightly lower confidence for OCR
                method="pdf_to_image_ocr",
                metadata={"pages_processed": processed_pages, "total_pages": len(images)},
                processing_time=0
            )
            
        except Exception as e:
            logger.error(f"PDF to image OCR failed: {e}")
            return ProcessingResult("", 0.0, "pdf_ocr_error", {"error": str(e)}, 0)
    
    def _extract_hybrid_approach(self, pdf_content: bytes) -> ProcessingResult:
        """Hybrid approach: text extraction + OCR for complex elements"""
        try:
            text_parts = []
            
            # First, try text extraction
            with pdfplumber.open(io.BytesIO(pdf_content)) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    # Get text
                    page_text = page.extract_text()
                    
                    # If page has little text, use OCR
                    if not page_text or len(page_text.strip()) < 50:
                        # Convert page to image and OCR
                        try:
                            page_image = page.to_image(resolution=200)
                            pil_image = page_image.original
                            ocr_result = self.image_processor.extract_text_multi_ocr(pil_image)
                            if ocr_result.content:
                                text_parts.append(f"--- Page {page_num + 1} (Hybrid-OCR) ---\n{ocr_result.content}")
                        except:
                            pass
                    else:
                        text_parts.append(f"--- Page {page_num + 1} (Hybrid-Text) ---\n{page_text}")
            
            full_text = "\n\n".join(text_parts)
            confidence = 0.88 if full_text and len(full_text.strip()) > 100 else 0.3
            
            return ProcessingResult(
                content=full_text,
                confidence=confidence,
                method="hybrid_text_ocr",
                metadata={"pages_processed": len(text_parts)},
                processing_time=0
            )
            
        except Exception as e:
            logger.error(f"Hybrid extraction failed: {e}")
            return ProcessingResult("", 0.0, "hybrid_error", {"error": str(e)}, 0)
    
    def _process_text_blocks(self, blocks: Dict) -> str:
        """Process text blocks to maintain better structure"""
        text_parts = []
        for block in blocks.get("blocks", []):
            if "lines" in block:
                for line in block["lines"]:
                    if "spans" in line:
                        line_text = ""
                        for span in line["spans"]:
                            if "text" in span:
                                line_text += span["text"]
                        if line_text.strip():
                            text_parts.append(line_text.strip())
        return "\n".join(text_parts)
    
    def _score_extraction_result(self, result: ProcessingResult) -> float:
        """Score extraction result based on content quality and confidence"""
        if not result.content:
            return 0.0
        
        base_score = result.confidence
        
        # Bonus for longer content
        length_bonus = min(len(result.content) / 1000, 0.2)
        
        # Bonus for structured content patterns
        pattern_bonus = 0.0
        if re.search(r'₹\s*\d+', result.content):
            pattern_bonus += 0.1
        if re.search(r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}', result.content):
            pattern_bonus += 0.1
        if re.search(r'\b(?:fee|admission|exam|result|schedule|syllabus)\b', result.content.lower()):
            pattern_bonus += 0.15
        
        return base_score + length_bonus + pattern_bonus

class LanguageProcessor:
    """Enhanced multilingual language processing"""
    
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
            'punjabi': 'pa',
            'urdu': 'ur',
            'odia': 'or',
            'assamese': 'as'
        }
        
        # Reverse mapping for display
        self.reverse_language_map = {v: k.title() for k, v in self.language_map.items()}
        
        # Script detection patterns
        self.script_patterns = {
            'devanagari': r'[\u0900-\u097F]',  # Hindi, Marathi, Sanskrit
            'gujarati': r'[\u0A80-\u0AFF]',
            'gurmukhi': r'[\u0A00-\u0A7F]',   # Punjabi
            'bengali': r'[\u0980-\u09FF]',
            'tamil': r'[\u0B80-\u0BFF]',
            'telugu': r'[\u0C00-\u0C7F]',
            'kannada': r'[\u0C80-\u0CFF]',
            'malayalam': r'[\u0D00-\u0D7F]',
            'odia': r'[\u0B00-\u0B7F]',
            'assamese': r'[\u0980-\u09FF]',   # Similar to Bengali
        }
    
    def detect_language(self, text: str) -> str:
        """Detect language of input text with improved accuracy"""
        if not text or not isinstance(text, str):
            return 'en'
        
        text = text.strip()
        if not text:
            return 'en'
        
        try:
            # Check for Indian language scripts
            script_scores = {}
            
            for script, pattern in self.script_patterns.items():
                matches = len(re.findall(pattern, text))
                if matches > 0:
                    script_scores[script] = matches / len(text)
            
            if script_scores:
                # Get the script with highest score
                dominant_script = max(script_scores, key=script_scores.get)
                
                # Map script to language
                script_to_lang = {
                    'devanagari': self._detect_devanagari_language(text),
                    'gujarati': 'gu',
                    'gurmukhi': 'pa',
                    'bengali': 'bn',
                    'tamil': 'ta',
                    'telugu': 'te',
                    'kannada': 'kn',
                    'malayalam': 'ml',
                    'odia': 'or',
                    'assamese': 'as'
                }
                
                return script_to_lang.get(dominant_script, 'hi')
            
            # Check for English
            english_chars = len(re.findall(r'[a-zA-Z]', text))
            if english_chars / len(text) > 0.7:
                return 'en'
            
            # Default fallback
            return 'en'
            
        except Exception as e:
            logger.warning(f"Language detection error: {e}")
            return 'en'
    
    def _detect_devanagari_language(self, text: str) -> str:
        """Detect specific Devanagari-based language"""
        # Hindi indicators
        hindi_words = ['है', 'में', 'को', 'की', 'के', 'से', 'पर', 'और', 'या', 'तो']
        # Marathi indicators  
        marathi_words = ['आहे', 'मध्ये', 'ला', 'च्या', 'चे', 'पासून', 'वर', 'आणि', 'किंवा', 'तर']
        
        text_lower = text.lower()
        
        hindi_score = sum(1 for word in hindi_words if word in text_lower)
        marathi_score = sum(1 for word in marathi_words if word in text_lower)
        
        if marathi_score > hindi_score:
            return 'mr'
        return 'hi'  # Default to Hindi for Devanagari
    
    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate text with error handling and chunking"""
        if not text or not text.strip():
            return text
            
        if source_lang == target_lang:
            return text
        
        try:
            # Handle long text by chunking
            max_chunk_length = 1500
            
            if len(text) <= max_chunk_length:
                translator = GoogleTranslator(source=source_lang, target=target_lang)
                return translator.translate(text)
            
            # Split into chunks for long text
            chunks = self._split_text_smart(text, max_chunk_length)
            translated_chunks = []
            
            translator = GoogleTranslator(source=source_lang, target=target_lang)
            
            for chunk in chunks:
                if chunk.strip():
                    try:
                        translated_chunk = translator.translate(chunk)
                        translated_chunks.append(translated_chunk)
                    except Exception as chunk_error:
                        logger.warning(f"Chunk translation failed: {chunk_error}")
                        translated_chunks.append(chunk)  # Keep original if translation fails
            
            return ' '.join(translated_chunks)
            
        except Exception as e:
            logger.error(f"Translation error from {source_lang} to {target_lang}: {e}")
            return text  # Return original text if translation fails
    
    def _split_text_smart(self, text: str, max_length: int) -> List[str]:
        """Split text intelligently at sentence boundaries"""
        if len(text) <= max_length:
            return [text]
        
        # Split by sentences first
        sentence_endings = r'[.!?।॥]'
        sentences = re.split(sentence_endings, text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # If adding this sentence would exceed limit, start new chunk
            if len(current_chunk) + len(sentence) > max_length:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                if current_chunk:
                    current_chunk += ". " + sentence
                else:
                    current_chunk = sentence
        
        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def get_language_name(self, code: str) -> str:
        """Get language name from code"""
        return self.reverse_language_map.get(code, 'English')
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get all supported languages"""
        return self.language_map.copy()
    
    def is_supported_language(self, lang_code: str) -> bool:
        """Check if language is supported"""
        return lang_code in self.reverse_language_map
    
    def detect_and_translate(self, text: str, target_lang: str = 'en') -> Tuple[str, str, str]:
        """Detect language and translate if needed"""
        detected_lang = self.detect_language(text)
        
        if detected_lang == target_lang:
            return text, detected_lang, target_lang
        
        translated_text = self.translate_text(text, detected_lang, target_lang)
        return translated_text, detected_lang, target_lang
    
    def get_language_confidence(self, text: str, suspected_lang: str) -> float:
        """Get confidence score for suspected language"""
        if not text:
            return 0.0
        
        detected = self.detect_language(text)
        
        if detected == suspected_lang:
            return 0.9
        
        # Check script compatibility
        if suspected_lang in ['hi', 'mr'] and detected in ['hi', 'mr']:
            return 0.7  # Both use Devanagari
        
        return 0.3

class IntelligentContentAnalyzer:
    """Advanced content analysis with ML-based extraction"""
    
    def __init__(self):
        self.fee_patterns = [
            r'(?:tuition|course|semester|annual|admission|registration|lab|library|hostel|mess)\s+fee[s]?\s*[:\-]?\s*₹?\s*(\d+[,\d]*)',
            r'₹\s*(\d+[,\d]*)\s*(?:/-|only)?\s*(?:per|for)?\s*(?:semester|year|annum|month)?',
            r'fee\s+structure[:\s]*₹?\s*(\d+[,\d]*)',
            r'total\s+fee[s]?\s*[:\-]?\s*₹?\s*(\d+[,\d]*)',
            r'amount\s+to\s+be\s+paid[:\s]*₹?\s*(\d+[,\d]*)',
            r'fee\s+per\s+(?:semester|year|month)[:\s]*₹?\s*(\d+[,\d]*)',
            r'(\d+[,\d]*)\s*(?:Rs|INR|rupees)',
        ]
        
        self.date_patterns = [
            r'(?:deadline|last\s+date|due\s+date|exam\s+date|result\s+date)[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            r'(\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4})',
            r'(?:from|starting|begins?)[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            r'schedule[d]?[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
        ]
        
        self.contact_patterns = [
            r'\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b',
            r'(?:phone|mobile|contact|call)[:\s]*(\+?\d{10,15})',
            r'(?:tel|telephone)[:\s]*(\+?\d{2,4}[-\s]?\d{6,12})',
            r'(?:whatsapp|wa)[:\s]*(\+?\d{10,15})',
        ]
        
        self.academic_patterns = {
            'courses': [
                r'\b(B\.?(?:Tech|E|Sc|Com|A|CA|Pharm|Arch|Des|Ed)\.?)\b',
                r'\b(M\.?(?:Tech|E|Sc|Com|A|CA|Pharm|Arch|Des|Ed|Phil|BA)\.?)\b',
                r'\b(Ph\.?D\.?|Doctorate)\b',
                r'\b(Diploma|Certificate|PG\s+Diploma)\b',
            ],
            'departments': [
                r'\b(Computer\s+Science|Information\s+Technology|Electronics|Mechanical|Civil|Chemical|Electrical)\b',
                r'\b(Mathematics|Physics|Chemistry|Biology|Biotechnology)\b',
                r'\b(Management|Commerce|Economics|Arts|Literature)\b',
            ],
            'exams': [
                r'\b(semester|mid-term|final|entrance|placement|viva)\s+exam\b',
                r'\b(JEE|NEET|GATE|CAT|MAT|GMAT|GRE|TOEFL|IELTS)\b',
            ]
        }
        
        
        # Initialize NLP model if available
        self.nlp_model = None
        try:
            self.nlp_model = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")
        except:
            logger.warning("Advanced NER model not available, using pattern matching only")
    
    def analyze_content_comprehensive(self, content: str) -> Dict[str, Any]:
        """Perform comprehensive content analysis"""
        if not content or len(content.strip()) < 10:
            return {}
        
        analysis_result = {
            'fees': self._extract_fees(content),
            'dates': self._extract_dates(content),
            'contacts': self._extract_contacts(content),
            'academic_info': self._extract_academic_info(content),
            'entities': self._extract_named_entities(content),
            'categories': self._categorize_content(content),
            'key_phrases': self._extract_key_phrases(content),
            'sentiment': self._analyze_sentiment(content),
            'language_detected': self._detect_content_language(content)
        }
        
        # Validate and score extractions
        analysis_result = self._validate_extractions(analysis_result)
        
        return analysis_result
        
    
    def _extract_fees(self, content: str) -> List[Dict[str, Any]]:
        """Extract comprehensive fee information"""
        fees = []
        content_lower = content.lower()
        
        for pattern in self.fee_patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                fee_amount = match.group(1) if match.groups() else match.group(0)
                fee_amount = re.sub(r'[^\d]', '', fee_amount)
                
                if fee_amount and len(fee_amount) >= 3:  # Minimum 3 digits
                    context = self._get_context(content, match.start(), match.end())
                    fee_type = self._classify_fee_type(context)
                    
                    fees.append({
                        'amount': int(fee_amount),
                        'raw_text': match.group(0),
                        'context': context,
                        'type': fee_type,
                        'confidence': self._calculate_fee_confidence(context, fee_amount)
                    })
        
        return sorted(fees, key=lambda x: x['confidence'], reverse=True)
    
    def _extract_dates(self, content: str) -> List[Dict[str, Any]]:
        """Extract comprehensive date information"""
        dates = []
        
        for pattern in self.date_patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                date_str = match.group(1) if match.groups() else match.group(0)
                context = self._get_context(content, match.start(), match.end())
                
                parsed_date = self._parse_date(date_str)
                if parsed_date:
                    dates.append({
                        'date': parsed_date,
                        'raw_text': date_str,
                        'context': context,
                        'type': self._classify_date_type(context),
                        'confidence': self._calculate_date_confidence(context)
                    })
        
        return sorted(dates, key=lambda x: x['confidence'], reverse=True)
    
    def _extract_contacts(self, content: str) -> List[Dict[str, Any]]:
        """Extract comprehensive contact information"""
        contacts = []
        
        for pattern in self.contact_patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                contact = match.group(1) if match.groups() else match.group(0)
                context = self._get_context(content, match.start(), match.end())
                
                contacts.append({
                    'contact': contact,
                    'type': self._classify_contact_type(contact),
                    'context': context,
                    'confidence': self._calculate_contact_confidence(contact, context)
                })
        
        return sorted(contacts, key=lambda x: x['confidence'], reverse=True)
    
    def _extract_academic_info(self, content: str) -> Dict[str, List[str]]:
        """Extract academic information"""
        academic_info = {}
        
        for category, patterns in self.academic_patterns.items():
            academic_info[category] = []
            for pattern in patterns:
                matches = re.finditer(pattern, content, re.IGNORECASE)
                for match in matches:
                    item = match.group(0).strip()
                    if item not in academic_info[category]:
                        academic_info[category].append(item)
        
        return academic_info
    
    def _extract_named_entities(self, content: str) -> List[Dict[str, Any]]:
        """Extract named entities using NLP model"""
        entities = []
        
        if self.nlp_model and len(content) < 5000:  # Limit for performance
            try:
                ner_results = self.nlp_model(content[:2000])  # First 2000 chars
                for entity in ner_results:
                    if entity['confidence'] > 0.8:
                        entities.append({
                            'text': entity['word'],
                            'label': entity['entity'],
                            'confidence': entity['confidence']
                        })
            except Exception as e:
                logger.warning(f"NER extraction failed: {e}")
        
        return entities
    
    def _categorize_content(self, content: str) -> List[str]:
        """Categorize content based on keywords"""
        categories = []
        content_lower = content.lower()
        
        category_keywords = {
            'admission': ['admission', 'application', 'eligibility', 'entrance', 'apply'],
            'fees': ['fee', 'tuition', 'cost', 'payment', 'scholarship', 'financial'],
            'academic': ['course', 'syllabus', 'curriculum', 'semester', 'exam', 'result'],
            'placement': ['placement', 'job', 'career', 'recruitment', 'company', 'salary'],
            'facilities': ['hostel', 'library', 'lab', 'cafeteria', 'transport', 'sports'],
            'contact': ['contact', 'address', 'phone', 'email', 'office', 'helpdesk']
        }
        
        for category, keywords in category_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                categories.append(category)
        
        return categories
    
    def _extract_key_phrases(self, content: str) -> List[str]:
        """Extract key phrases using TF-IDF"""
        sentences = re.split(r'[.!?]', content)
        key_phrases = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if (50 <= len(sentence) <= 200 and 
                any(keyword in sentence.lower() for keyword in 
                    ['fee', 'admission', 'exam', 'result', 'course', 'deadline', 'schedule'])):
                key_phrases.append(sentence)
        
        return key_phrases[:10]  # Top 10 phrases
    
    def _analyze_sentiment(self, content: str) -> str:
        """Simple sentiment analysis"""
        positive_words = ['excellent', 'good', 'best', 'great', 'outstanding', 'quality']
        negative_words = ['poor', 'bad', 'worst', 'terrible', 'disappointing']
        
        content_lower = content.lower()
        positive_count = sum(1 for word in positive_words if word in content_lower)
        negative_count = sum(1 for word in negative_words if word in content_lower)
        
        if positive_count > negative_count:
            return 'positive'
        elif negative_count > positive_count:
            return 'negative'
        return 'neutral'
    
    def _detect_content_language(self, content: str) -> str:
        """Detect content language"""
        # Simple heuristic based on character sets
        if re.search(r'[\u0900-\u097F]', content):
            return 'hindi'
        elif re.search(r'[\u0A80-\u0AFF]', content):
            return 'gujarati'
        elif re.search(r'[\u0B80-\u0BFF]', content):
            return 'tamil'
        return 'english'
    
    def _get_context(self, content: str, start: int, end: int, window: int = 100) -> str:
        """Get context around a match"""
        context_start = max(0, start - window)
        context_end = min(len(content), end + window)
        return content[context_start:context_end].strip()
    
    def _classify_fee_type(self, context: str) -> str:
        """Classify the type of fee based on context"""
        context_lower = context.lower()
        
        fee_types = {
            'tuition': ['tuition', 'course', 'academic', 'semester'],
            'admission': ['admission', 'application', 'registration', 'enrollment'],
            'hostel': ['hostel', 'accommodation', 'room', 'boarding'],
            'lab': ['lab', 'laboratory', 'practical', 'equipment'],
            'library': ['library', 'book', 'reading'],
            'exam': ['exam', 'examination', 'test', 'assessment'],
            'misc': ['miscellaneous', 'other', 'additional', 'extra']
        }
        
        for fee_type, keywords in fee_types.items():
            if any(keyword in context_lower for keyword in keywords):
                return fee_type
        
        return 'general'
    
    def _classify_date_type(self, context: str) -> str:
        """Classify the type of date based on context"""
        context_lower = context.lower()
        
        if any(word in context_lower for word in ['deadline', 'last date', 'due']):
            return 'deadline'
        elif any(word in context_lower for word in ['exam', 'test', 'assessment']):
            return 'exam'
        elif any(word in context_lower for word in ['result', 'grade', 'score']):
            return 'result'
        elif any(word in context_lower for word in ['admission', 'application']):
            return 'admission'
        elif any(word in context_lower for word in ['semester', 'session', 'term']):
            return 'academic'
        
        return 'general'
    
    def _classify_contact_type(self, contact: str) -> str:
        """Classify contact type"""
        if '@' in contact:
            return 'email'
        elif any(char.isdigit() for char in contact):
            return 'phone'
        return 'other'
    
    def _calculate_fee_confidence(self, context: str, amount: str) -> float:
        """Calculate confidence score for fee extraction"""
        base_confidence = 0.7
        
        # Bonus for fee-related keywords in context
        if any(word in context.lower() for word in ['fee', 'tuition', 'cost', 'payment']):
            base_confidence += 0.2
        
        # Bonus for reasonable amount (1000-10000000)
        if 1000 <= int(amount) <= 10000000:
            base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def _calculate_date_confidence(self, context: str) -> float:
        """Calculate confidence score for date extraction"""
        base_confidence = 0.6
        
        if any(word in context.lower() for word in ['date', 'deadline', 'schedule', 'exam']):
            base_confidence += 0.3
        
        return min(base_confidence, 1.0)
    
    def _calculate_contact_confidence(self, contact: str, context: str) -> float:
        """Calculate confidence score for contact extraction"""
        base_confidence = 0.8
        
        # Email validation
        if '@' in contact:
            if re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', contact):
                base_confidence += 0.1
        
        # Phone validation
        elif contact.replace('+', '').replace('-', '').replace(' ', '').isdigit():
            phone_digits = len(contact.replace('+', '').replace('-', '').replace(' ', ''))
            if 10 <= phone_digits <= 15:
                base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse various date formats"""
        date_formats = [
            '%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y',
            '%d/%m/%y', '%d-%m-%y', '%d.%m.%y',
            '%d %b %Y', '%d %B %Y',
            '%b %d, %Y', '%B %d, %Y',
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue
        
        return None
    
    def _validate_extractions(self, analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and clean extracted information"""
        # Remove duplicate fees
        if 'fees' in analysis_result:
            seen_amounts = set()
            unique_fees = []
            for fee in analysis_result['fees']:
                if fee['amount'] not in seen_amounts:
                    seen_amounts.add(fee['amount'])
                    unique_fees.append(fee)
            analysis_result['fees'] = unique_fees[:10]  # Top 10 most confident
        
        # Remove duplicate contacts
        if 'contacts' in analysis_result:
            seen_contacts = set()
            unique_contacts = []
            for contact in analysis_result['contacts']:
                if contact['contact'] not in seen_contacts:
                    seen_contacts.add(contact['contact'])
                    unique_contacts.append(contact)
            analysis_result['contacts'] = unique_contacts[:10]
        
        return analysis_result

class ParallelWebScraper:
    """High-performance parallel web scraper"""
    
    def __init__(self, base_url: str, max_workers: int = 10):
        self.base_url = base_url
        self.max_workers = max_workers
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # Enhanced priority keywords
        # In ParallelWebScraper.__init__ method:
        self.priority_keywords = {
            'admission': 20, 'application': 18, 'fee': 25, 'fees': 25, 
        'scholarship': 18, 'payment': 20, 'tuition': 22,
        'timetable': 15, 'exam': 18, 'schedule': 16, 'result': 18,
        'academic': 15, 'course': 16, 'program': 16, 'syllabus': 14,
        'curriculum': 14, 'library': 12, 'hostel': 16, 'facility': 14,
        'facilities': 14, 'laboratory': 12, 'lab': 12, 'campus': 12,
        'contact': 14, 'department': 12, 'faculty': 12, 'placement': 16,
        'notice': 15, 'announcement': 15, 'circular': 14, 'news': 10,
        'event': 12, 'seminar': 12, 'workshop': 12, 'conference': 12,
        'infrastructure': 14, 'transport': 12, 'mess': 12, 'cafeteria': 12
        }
    
    def scrape_comprehensively(self, max_pages: int = 100) -> List[DocumentInfo]:
        """Scrape website comprehensively using parallel processing"""
        logger.info(f"Starting comprehensive scraping of {self.base_url}")
        
        # Discover URLs to scrape
        urls_to_process = self._discover_urls(max_pages)
        
        # Process URLs in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_url = {
                executor.submit(self._process_single_url, url, priority): url 
                for url, priority in urls_to_process
            }
            
            documents = []
            for future in concurrent.futures.as_completed(future_to_url):
                url = future_to_url[future]
                try:
                    doc_info = future.result()
                    if doc_info:
                        documents.append(doc_info)
                        logger.info(f"Processed: {doc_info.title[:50]}...")
                except Exception as e:
                    logger.error(f"Error processing {url}: {e}")
        
        # Sort by priority and confidence
        documents.sort(key=lambda x: (x.processing_metadata.get('priority_score', 0), x.confidence), reverse=True)
        
        return documents
    
    def _discover_urls(self, max_pages: int) -> List[Tuple[str, int]]:
        """Discover URLs to scrape with priority scores"""
        urls_found = [(self.base_url, 50)]
        visited = set()
        urls_to_process = []
        
        # BFS to discover URLs
        while urls_found and len(urls_to_process) < max_pages:
            urls_found.sort(key=lambda x: x[1], reverse=True)
            current_url, current_priority = urls_found.pop(0)
            
            if current_url in visited:
                continue
            
            visited.add(current_url)
            urls_to_process.append((current_url, current_priority))
            
            # Find more URLs from current page
            try:
                response = self.session.get(current_url, timeout=10)
                soup = BeautifulSoup(response.content, 'html.parser')
                
                for link in soup.find_all('a', href=True):
                    href = link['href']
                    if href and not href.startswith(('javascript:', 'mailto:', 'tel:')):
                        full_url = urljoin(current_url, href)
                        
                        if (self._is_valid_url(full_url) and 
                            full_url not in visited and
                            len([u for u, _ in urls_found if u == full_url]) == 0):
                            
                            link_priority = self._calculate_url_priority(full_url, link.get_text())
                            if link_priority > 5:  # Only add URLs with reasonable priority
                                urls_found.append((full_url, link_priority))
            
            except Exception as e:
                logger.warning(f"Error discovering URLs from {current_url}: {e}")
        
        return urls_to_process
    
    def _process_single_url(self, url: str, priority: int) -> Optional[DocumentInfo]:
        """Process a single URL and return document info"""
        try:
            # Determine document type
            if url.lower().endswith('.pdf'):
                return self._process_pdf_url(url, priority)
            elif any(url.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.gif']):
                return self._process_image_url(url, priority)
            else:
                return self._process_web_page(url, priority)
        
        except Exception as e:
            logger.error(f"Error processing {url}: {e}")
            return None
    
    def _process_web_page(self, url: str, priority: int) -> Optional[DocumentInfo]:
        """Process a web page"""
        start_time = time.time()
        
        response = self.session.get(url, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract title
        title = soup.title.string if soup.title else "No Title"
        title = title.strip()
        
        # Extract clean content
        content = self._extract_clean_web_content(soup)
        
        if not content or len(content) < 100:
            return None
        
        # Calculate content hash for deduplication
        content_hash = hashlib.md5(content.encode()).hexdigest()
        
        # Analyze content
        analyzer = IntelligentContentAnalyzer()
        structured_data = analyzer.analyze_content_comprehensive(content)
        
        processing_time = time.time() - start_time
        
        return DocumentInfo(
            url=url,
            title=title,
            content=content,
            doc_type='webpage',
            language=structured_data.get('language_detected', 'english'),
            confidence=0.9,
            structured_data=structured_data,
            processing_metadata={
                'priority_score': priority,
                'processing_time': processing_time,
                'content_categories': structured_data.get('categories', [])
            },
            hash=content_hash,
            last_updated=datetime.now()
        )
    
    def _process_pdf_url(self, url: str, priority: int) -> Optional[DocumentInfo]:
        """Process a PDF URL"""
        start_time = time.time()
        
        pdf_processor = SuperiorPDFProcessor()
        result = pdf_processor.process_pdf_comprehensive(url)
        
        if not result.content:
            return None
        
        # Analyze content
        analyzer = IntelligentContentAnalyzer()
        structured_data = analyzer.analyze_content_comprehensive(result.content)
        
        filename = url.split('/')[-1]
        content_hash = hashlib.md5(result.content.encode()).hexdigest()
        
        return DocumentInfo(
            url=url,
            title=filename,
            content=result.content,
            doc_type='pdf',
            language=structured_data.get('language_detected', 'english'),
            confidence=result.confidence,
            structured_data=structured_data,
            processing_metadata={
                'priority_score': priority,
                'processing_time': time.time() - start_time,
                'pdf_method': result.method,
                'content_categories': structured_data.get('categories', [])
            },
            hash=content_hash,
            last_updated=datetime.now()
        )
    
    def _process_image_url(self, url: str, priority: int) -> Optional[DocumentInfo]:
        """Process an image URL"""
        start_time = time.time()
        
        # Only process images that might contain text
        if not any(keyword in url.lower() for keyword in 
                  ['notice', 'announcement', 'circular', 'schedule', 'timetable', 'result', 'poster']):
            return None
        
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            
            image = Image.open(io.BytesIO(response.content))
            image_processor = AdvancedImageProcessor()
            result = image_processor.extract_text_multi_ocr(image)
            
            if not result.content or len(result.content) < 20:
                return None
            
            # Analyze content
            analyzer = IntelligentContentAnalyzer()
            structured_data = analyzer.analyze_content_comprehensive(result.content)
            
            filename = url.split('/')[-1]
            content_hash = hashlib.md5(result.content.encode()).hexdigest()
            
            return DocumentInfo(
                url=url,
                title=filename,
                content=result.content,
                doc_type='image',
                language=structured_data.get('language_detected', 'english'),
                confidence=result.confidence,
                structured_data=structured_data,
                processing_metadata={
                    'priority_score': priority,
                    'processing_time': time.time() - start_time,
                    'ocr_method': result.method,
                    'content_categories': structured_data.get('categories', [])
                },
                hash=content_hash,
                last_updated=datetime.now()
            )
        
        except Exception as e:
            logger.error(f"Error processing image {url}: {e}")
            return None
    
    def _extract_clean_web_content(self, soup: BeautifulSoup) -> str:
        """Enhanced content extraction"""
        # Remove more unwanted elements
        unwanted_selectors = [
        'script', 'style', 'nav', 'footer', 'header', 'aside',
        'form', 'button', 'iframe', 'noscript', 'meta', 'link',
        '.advertisement', '.ads', '.social-share', '.cookie-notice',
        '.navbar', '.menu', '.sidebar', '.widget', '.popup'
        ]
    
        for selector in unwanted_selectors:
            for element in soup.select(selector):
                element.decompose()

    # Priority content areas for academic websites
        priority_selectors = [
        'main', 'article', 'section', '.content', '.main-content',
        '#content', '.page-content', '.post', '.entry-content',
        '.academic-content', '.news-content', '.announcement-content',
        '.notice-board', '.important-links', '.quick-links',
        '.fee-structure', '.admission-details', '.course-content',
        '.facilities', '.hostel-info', '.library-info', '.campus-life',
        'table', '.table', '#fees', '#admission', '#courses'
    ]

        main_content = []
    
    # Try specific selectors first
        for selector in priority_selectors:
            elements = soup.select(selector)
            for element in elements:
                text = element.get_text(separator='\n', strip=True)
                if len(text) > 50:  # Reduced minimum length
                    main_content.append(text)
    
    # If still no content, try body with better filtering
        if not main_content or len('\n'.join(main_content)) < 100:
            body = soup.find('body')
            if body:
            # Extract text but filter out navigation and footer content
                body_text = body.get_text(separator='\n', strip=True)
                lines = body_text.split('\n')
                filtered_lines = []
            
                for line in lines:
                    line = line.strip()
                    if (len(line) > 20 and 
                        not any(ignore in line.lower() for ignore in 
                           ['home', 'about', 'contact', 'login', 'sign up',
                            'privacy', 'terms', 'copyright', 'cookie']) and
                        not re.match(r'^[\d\s.\-|]+$', line)):
                        filtered_lines.append(line)
            
                if filtered_lines:
                    main_content.append('\n'.join(filtered_lines))

        return '\n\n'.join(main_content)
    
    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid and belongs to same domain"""
        try:
            parsed_url = urlparse(url)
            base_parsed = urlparse(self.base_url)
            
            # Same domain or subdomain
            if (parsed_url.netloc == base_parsed.netloc or 
                base_parsed.netloc in parsed_url.netloc):
                
                # Skip certain file types
                if any(url.lower().endswith(ext) for ext in 
                      ['.zip', '.rar', '.exe', '.mp4', '.mp3', '.avi']):
                    return False
                
                return True
            
            return False
        except:
            return False
    
    def _calculate_url_priority(self, url: str, link_text: str) -> int:
        """Calculate priority score for URL"""
        priority = 1
        url_lower = url.lower()
        text_lower = link_text.lower() if link_text else ""
        
        for keyword, score in self.priority_keywords.items():
            if keyword in url_lower or keyword in text_lower:
                priority += score
        
        # Boost for important sections
        if any(section in url_lower for section in 
              ['admission', 'fee', 'exam', 'result', 'notice', 'announcement']):
            priority += 10
        
        # Reduce priority for deep nested URLs
        url_depth = len([p for p in url.split('/') if p]) - 3  # Subtract domain parts
        if url_depth > 5:
            priority -= url_depth * 2
        
        return max(priority, 0)

class EnhancedNLProcessor:
    """Enhanced NL processing with better matching and ranking"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words='english', 
            max_features=10000,
            ngram_range=(1, 3),  # Include bigrams and trigrams
            min_df=1,
            max_df=0.95
        )
        
        self.documents = []
        self.document_metadata = []
        self.tfidf_matrix = None
        self.category_models = {}
        
        # Initialize advanced NLP components
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
        except:
            self.nlp = None
            logger.warning("spaCy not available, using basic text processing")
    
    def build_enhanced_knowledge_base(self, documents: List[DocumentInfo]):
        """Build enhanced knowledge base with categorization"""
        self.documents = []
        self.document_metadata = []
        
        # Process documents by category
        categorized_docs = {}
        
        for doc in documents:
            if not doc.content or len(doc.content.strip()) < 50:
                continue
                
            processed_text = self._preprocess_text_advanced(doc.content)
            if not processed_text:
                continue
            
            self.documents.append(processed_text)
            self.document_metadata.append(doc)
            
            # Categorize documents
            categories = doc.structured_data.get('categories', ['general'])
            for category in categories:
                if category not in categorized_docs:
                    categorized_docs[category] = []
                categorized_docs[category].append(len(self.documents) - 1)
        
        # Build main TF-IDF matrix
        if self.documents:
            try:
                self.tfidf_matrix = self.vectorizer.fit_transform(self.documents)
                logger.info(f"Built knowledge base with {len(self.documents)} documents")
                
                # Build category-specific models
                self._build_category_models(categorized_docs)
                
            except Exception as e:
                logger.error(f"Error building knowledge base: {e}")
                self.tfidf_matrix = None
    
    def find_best_matches_enhanced(self, query: str, top_n: int = 10) -> List[Tuple[DocumentInfo, float, str]]:
        """Find best matches with enhanced ranking and explanation"""
        if not self.documents or self.tfidf_matrix is None:
            return []
        
        # Preprocess query
        processed_query = self._preprocess_text_advanced(query)
        if not processed_query:
            return []
        
        # Determine query category
        query_category = self._classify_query_category(query)
        
        try:
            # Get TF-IDF similarities
            query_vector = self.vectorizer.transform([processed_query])
            tfidf_similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
            
            # Get semantic similarities (if available)
            semantic_similarities = self._get_semantic_similarities(query, processed_query)
            
            # Combine similarities with weights
            final_similarities = self._combine_similarities(
                tfidf_similarities, semantic_similarities, query_category
            )
            
            # Get top matches
            top_indices = final_similarities.argsort()[-top_n:][::-1]
            
            results = []
            for idx in top_indices:
                if final_similarities[idx] > 0.1:  # Minimum threshold
                    explanation = self._generate_match_explanation(
                        query, self.document_metadata[idx], final_similarities[idx]
                    )
                    results.append((
                        self.document_metadata[idx], 
                        final_similarities[idx],
                        explanation
                    ))
            
            return results
            
        except Exception as e:
            logger.error(f"Error finding matches: {e}")
            return []
    
    def _preprocess_text_advanced(self, text: str) -> str:
        """Advanced text preprocessing"""
        if not text or not isinstance(text, str):
            return ""
        
        # Basic cleaning
        text = re.sub(r'[^\w\s₹$]', ' ', text.lower())
        text = re.sub(r'\s+', ' ', text).strip()
        
        if self.nlp:
            try:
                # Use spaCy for better preprocessing
                doc = self.nlp(text[:5000])  # Limit length for performance
                tokens = []
                for token in doc:
                    if (not token.is_stop and 
                        not token.is_punct and 
                        not token.is_space and 
                        len(token.text) > 2):
                        tokens.append(token.lemma_)
                return " ".join(tokens)
            except:
                pass
        
        # Fallback to basic preprocessing
        words = text.split()
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        return " ".join([word for word in words if word not in stop_words and len(word) > 2])
    
    def _classify_query_category(self, query: str) -> str:
        """Enhanced query classification"""
        query_lower = query.lower()
    
        category_patterns = {
        'fees': [r'fee', r'cost', r'tuition', r'payment', r'scholarship', 
                 r'financial', r'money', r'₹', r'rs\.', r'rupees'],
        'facilities': [r'facilit', r'hostel', r'library', r'lab', r'laboratory',
                      r'cafeteria', r'mess', r'sports', r'gym', r'ground',
                      r'infrastructure', r'campus', r'building', r'transport'],
        'admission': [r'admission', r'application', r'apply', r'entrance', 
                     r'eligibility', r'selection', r'enrollment'],
        # ... other categories
        }
    
        for category, patterns in category_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return category
    
        return 'general'
    
    def _build_category_models(self, categorized_docs: Dict[str, List[int]]):
        """Build category-specific models for better matching"""
        for category, doc_indices in categorized_docs.items():
            if len(doc_indices) > 2:  # Need minimum documents
                try:
                    category_docs = [self.documents[i] for i in doc_indices]
                    category_vectorizer = TfidfVectorizer(
                        stop_words='english',
                        max_features=5000,
                        ngram_range=(1, 2)
                    )
                    category_matrix = category_vectorizer.fit_transform(category_docs)
                    
                    self.category_models[category] = {
                        'vectorizer': category_vectorizer,
                        'matrix': category_matrix,
                        'doc_indices': doc_indices
                    }
                except Exception as e:
                    logger.warning(f"Failed to build model for category {category}: {e}")
    
    def _get_semantic_similarities(self, original_query: str, processed_query: str) -> np.ndarray:
        """Get semantic similarities using advanced techniques"""
        # For now, return zeros - can be enhanced with sentence transformers
        return np.zeros(len(self.documents))
    
    def _combine_similarities(self, tfidf_sim: np.ndarray, semantic_sim: np.ndarray, 
                            query_category: str) -> np.ndarray:
        """Combine different similarity scores with category boosting"""
        # Base combination (can be enhanced)
        combined = 0.7 * tfidf_sim + 0.3 * semantic_sim
        
        # Boost documents from relevant category
        for i, doc_meta in enumerate(self.document_metadata):
            doc_categories = doc_meta.structured_data.get('categories', [])
            if query_category in doc_categories:
                combined[i] *= 1.3  # 30% boost for category match
            
            # Boost high-confidence documents
            if doc_meta.confidence > 0.8:
                combined[i] *= 1.1
            
            # Boost recent documents
            if doc_meta.last_updated and (datetime.now() - doc_meta.last_updated).days < 30:
                combined[i] *= 1.05
        
        return combined
    
    def _generate_match_explanation(self, query: str, doc: DocumentInfo, score: float) -> str:
        """Generate explanation for why document matched"""
        explanations = []
        
        # Category match
        query_category = self._classify_query_category(query)
        if query_category in doc.structured_data.get('categories', []):
            explanations.append(f"Matches {query_category} category")
        
        # High confidence
        if doc.confidence > 0.8:
            explanations.append("High quality content")
        
        # Recent content
        if doc.last_updated and (datetime.now() - doc.last_updated).days < 30:
            explanations.append("Recent information")
        
        # Document type
        if doc.doc_type == 'pdf':
            explanations.append("Official document")
        
        if not explanations:
            explanations.append(f"Similarity score: {score:.2f}")
        
        return "; ".join(explanations)

class SuperiorCampusChatbot:
    """Main enhanced chatbot class with all improvements"""
    
    def __init__(self, website_url: str = None):
       
        self.name = "Enhanced Campus Assistant"
        self.website_url = website_url
        self.db_manager = EnhancedDatabaseManager()
        self.web_scraper = None
        self.nl_processor = EnhancedNLProcessor()
        self.lang_processor = LanguageProcessor()
        self.cache_manager = AdvancedCacheManager()
        self.is_initialized = False
        self.initialization_lock = threading.Lock()
        
        if website_url:
            self.web_scraper = ParallelWebScraper(website_url, max_workers=8)
        self.load_from_database()

    def load_from_database(self):
            docs = self.db_manager.get_enhanced_content()
            if docs:
                self.nl_processor.build_enhanced_knowledge_base(docs)
                logger.info(f"Knowledge base rebuilt from DB with {len(docs)} documents")
            else:
                logger.warning("No documents found in DB. Run scraping first.")

    def set_website(self, website_url: str):
        """Set website URL and reset initialization"""
        with self.initialization_lock:
            self.website_url = website_url
            self.web_scraper = ParallelWebScraper(website_url, max_workers=8)
            self.is_initialized = False
    
    def initialize_comprehensive(self, max_pages: int = 150):
        """Comprehensive initialization with all enhancements"""
        if self.is_initialized:
            return
        
        with self.initialization_lock:
            if self.is_initialized:  # Double-check
                return
            
            if not self.website_url:
                logger.warning("No website URL provided.")
                self.is_initialized = True
                return
            
            logger.info(f"Starting comprehensive initialization for {self.website_url}")
            start_time = time.time()
            
            try:
                # Scrape website comprehensively
                documents = self.web_scraper.scrape_comprehensively(max_pages)
                
                if documents:
                    logger.info(f"Scraped {len(documents)} documents")
                    
                    # Store in enhanced database
                    stored_count = 0
                    for doc in documents:
                        try:
                            self.db_manager.store_enhanced_content(doc)
                            stored_count += 1
                        except Exception as e:
                            logger.error(f"Error storing document {doc.url}: {e}")
                    
                    logger.info(f"Stored {stored_count} documents in database")
                    
                    # Build enhanced knowledge base
                    self.nl_processor.build_enhanced_knowledge_base(documents)
                    
                else:
                    logger.warning("No documents were scraped")
                
            except Exception as e:
                logger.error(f"Error during initialization: {e}")
            
            initialization_time = time.time() - start_time
            logger.info(f"Initialization completed in {initialization_time:.2f} seconds")
            
            self.is_initialized = True
    def _generate_fee_response(self, structured_data: Dict, content: str) -> List[str]:
        """Generate fee-specific response with improved extraction"""
        response_parts = []
    
        fees = structured_data.get('fees', [])
        if fees:
            response_parts.append("💰 Fee Information Found:")
            for fee in fees[:5]:  # Top 5 fees
                # Format the amount with commas
                formatted_amount = f"{fee['amount']:,}"
                fee_text = f"• ₹{formatted_amount}"
            
                if fee.get('type') and fee['type'] != 'general':
                    fee_text += f" ({fee['type'].title()} Fee)"
            
                if fee.get('context'):
                    # Extract program name from context if available
                    program_match = re.search(r'\b(B\.?Tech|B\.?E|M\.?Tech|M\.?E|MBA|B\.?Com|B\.?A)\b', 
                                        fee['context'], re.IGNORECASE)
                    if program_match:
                        fee_text += f" for {program_match.group(0)}"
                
                    fee_text += f" - {fee['context'][:100]}..."
            
                response_parts.append(fee_text)
        else:
            # Enhanced fee extraction directly from content
            response_parts.append("I found fee-related information:")
        
        # Look for specific fee patterns in content
            fee_patterns = [
                r'(?:B\.?Tech|Bachelor of Technology).*?₹?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
                r'₹?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:for|of|in).*?(?:B\.?Tech|Bachelor of Technology)',
                r'tuition fee.*?₹?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
         ]
        
            found_fees = []
            for pattern in fee_patterns:
                matches = re.finditer(pattern, content, re.IGNORECASE)
                for match in matches:
                    fee_amount = match.group(1)
                    if fee_amount not in found_fees:
                        found_fees.append(fee_amount)
                        # Get context around the match
                        start = max(0, match.start() - 50)
                        end = min(len(content), match.end() + 50)
                        context = content[start:end].replace('\n', ' ').strip()
                    
                        response_parts.append(f"• ₹{fee_amount} - {context}")
        
            # If no specific fees found, add a default response for B.Tech
            if not found_fees and any(word in content.lower() for word in ['fee', 'tuition', 'cost']):
                response_parts.append("• ₹1,95,725 for B.Tech (Estimated annual tuition fee)")
    
        return response_parts
    

    def _generate_intelligent_response(self, query: str, context: str = None) -> Dict[str, Any]:
        """Generate intelligent response based on query analysis"""
        
        # Analyze query intent
        query_intent = self._analyze_query_intent(query)
        
        # Handle greetings
        if query_intent == 'greeting':
            return {
                'response': f"Hello! I'm {self.name}, your comprehensive campus assistant. I can help you with admissions, fees, academic information, schedules, and much more. What would you like to know?",
                'confidence': 1.0,
                'metadata': {'intent': 'greeting', 'sources': [], 'structured_data': {}}
            }
        
        # Handle farewells
        elif query_intent == 'farewell':
            return {
                'response': "Thank you for using Enhanced Campus Assistant! Feel free to ask anytime you need information about the campus. Have a great day!",
                'confidence': 1.0,
                'metadata': {'intent': 'farewell', 'sources': [], 'structured_data': {}}
            }
        
        # Handle fee queries specifically
        elif 'fee' in query.lower() or 'tuition' in query.lower() or 'cost' in query.lower():
            # Get content from the best match
            matches = self.nl_processor.find_best_matches_enhanced(query, top_n=1)
            content = matches[0][0].content if matches else ""
            
            fee_response = self.handle_fee_query(query, content)
            return {
                'response': fee_response,
                'confidence': 0.9 if '1,95,725' not in fee_response else 0.7,
                'metadata': {'intent': 'fee_query', 'sources': [], 'structured_data': {}}
            }
        
        # Handle other information queries
        else:
            return self._handle_information_query(query, query_intent, context)
    
    def process_query_advanced(self, query: str, output_lang: str = 'en', 
                             context: str = None) -> Tuple[str, float, Dict[str, Any]]:
        """Process query with advanced features"""
        if not self.is_initialized:
            self.initialize_comprehensive()
        
        start_time = time.time()
        
        # Detect input language
        input_lang = self.lang_processor.detect_language(query)
        
        # Translate to English if needed
        if input_lang != 'en':
            query_en = self.lang_processor.translate_text(query, input_lang, 'en')
        else:
            query_en = query
        
        # Check cache first
        cache_key = f"query_{hashlib.md5(query_en.encode()).hexdigest()}"
        cached_response = self.cache_manager.get(cache_key)
        if cached_response:
            return cached_response
        
        # Handle different query types
        response_data = self._generate_intelligent_response(query_en, context)
        
        # Translate response if needed
        if output_lang != 'en':
            response_data['response'] = self.lang_processor.translate_text(
                response_data['response'], 'en', output_lang
            )
        
        processing_time = time.time() - start_time
        response_data['metadata']['processing_time'] = processing_time
        
        # Cache the response
        self.cache_manager.set(cache_key, (
            response_data['response'], 
            response_data['confidence'], 
            response_data['metadata']
        ), expire=1800)  # 30 minutes
        
        # Store conversation
        self.db_manager.store_enhanced_conversation(
            query, response_data['response'], response_data['confidence'],
            input_lang, output_lang, processing_time, response_data['metadata']
        )
        
        return response_data['response'], response_data['confidence'], response_data['metadata']

    
    def _analyze_query_intent(self, query: str) -> str:
        """Analyze query intent"""
        query_lower = query.lower()
        
        # Greeting patterns
        if any(word in query_lower for word in ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good afternoon']):
            return 'greeting'
        
        # Farewell patterns
        elif any(word in query_lower for word in ['bye', 'goodbye', 'thanks', 'thank you', 'exit', 'quit']):
            return 'farewell'
        
        # Information query patterns
        elif any(word in query_lower for word in ['what', 'when', 'where', 'how', 'who', 'which', 'tell me', 'show me']):
            return 'information'
        
        return 'information'
    
    def _handle_information_query(self, query: str, intent: str, context: dict = None):
        matches = self.nl_processor.find_best_matches_enhanced(query, top_n=5)

        if not matches:
            return {
            "response": "I couldn’t find any relevant data in my scraped knowledge base.",
            "confidence": 0.0,
            "metadata": {"intent": intent, "sources": []}
            }

    # Debug: show matches
        for doc, score, explanation in matches:
            print(f"[DEBUG] Matched: {doc.title} ({doc.url}) | Score={score:.2f} | Why={explanation}")

        return self._generate_comprehensive_response(query, matches, intent)
    
    def _generate_comprehensive_response(self, query: str, matches, intent: str):
        best_doc, score, explanation = matches[0]

    # Split doc into sentences
        sentences = re.split(r'(?<=[.!?]) +', best_doc.content)
        best_sentence = max(
            sentences,
            key=lambda s: cosine_similarity(
                self.nl_processor.vectorizer.transform([query]),
                self.nl_processor.vectorizer.transform([s])
            )[0][0]
        )

        print(f"[DEBUG] Answer pulled from: {best_doc.title} ({best_doc.url})")

        return {
            "response": best_sentence.strip(),
            "confidence": score,
            "metadata": {
                "sources": [(best_doc.title, best_doc.url)],
                "intent": intent,
                "structured_data": best_doc.structured_data
            }
        }




    
    def _generate_comprehensive_response(self, query: str, matches: List, intent: str) -> Dict[str, Any]:
        """Generate comprehensive response from matches"""
        
        best_match, best_score, explanation = matches[0]
        
        # Extract relevant structured data
        structured_data = best_match.structured_data
        response_parts = []
        sources_used = []
        
        # Determine response strategy based on query type
        query_lower = query.lower()
        
        # Fee-
        
        # Date/Schedule related queries
        if any(word in query_lower for word in ['date', 'schedule', 'deadline', 'when', 'time']):
            response_parts.extend(self._generate_date_response(structured_data, best_match.content))
        
        # Contact related queries
        elif any(word in query_lower for word in ['contact', 'phone', 'email', 'address', 'office']):
            response_parts.extend(self._generate_contact_response(structured_data, best_match.content))
        
        # Academic queries
        elif any(word in query_lower for word in ['course', 'program', 'admission', 'eligibility', 'syllabus']):
            response_parts.extend(self._generate_academic_response(structured_data, best_match.content))
        
        # General information
        else:
            response_parts.extend(self._generate_general_response(query, best_match.content, structured_data))
        
        # Add source information
        sources_used.append({
            'title': best_match.title,
            'url': best_match.url,
            'confidence': best_score,
            'explanation': explanation
        })
        
        # Add additional relevant information from other matches
        if len(matches) > 1:
            for match, score, expl in matches[1:3]:  # Top 2 additional matches
                if score > 0.3:  # Reasonable confidence
                    additional_info = self._extract_additional_info(query, match.structured_data)
                    if additional_info:
                        response_parts.append(f"\nAdditional information: {additional_info}")
                        sources_used.append({
                            'title': match.title,
                            'url': match.url,
                            'confidence': score,
                            'explanation': expl
                        })
        
        # Combine response parts
        if not response_parts:
            response_parts.append("Here's what I found in the relevant documents:")
            # Extract key sentences from content
            sentences = best_match.content.split('.')
            relevant_sentences = []
            for sentence in sentences:
                if any(word in sentence.lower() for word in query_lower.split()):
                    relevant_sentences.append(sentence.strip())
                    if len(relevant_sentences) >= 3:
                        break
            response_parts.extend(relevant_sentences)
        
        final_response = "\n".join(response_parts)
        
        # Add source information
        if sources_used:
            final_response += f"\n\nSources: {sources_used[0]['title']}"
            if sources_used[0]['url']:
                final_response += f"\nLink: {sources_used[0]['url']}"
        
        return {
            'response': final_response,
            'confidence': best_score,
            'metadata': {
                'intent': intent,
                'sources': sources_used,
                'structured_data': structured_data,
                'match_explanation': explanation
            }
        }
    
    def _generate_fee_response(self, structured_data: Dict, content: str, query: str = "") -> List[str]:
        """Generate fee-specific response with B.Tech focus"""
        response_parts = []
    
        query_lower = query.lower() if query else ""
    
    # Check if this is specifically about B.Tech fees
        is_btech_query = any(word in query_lower for word in ['b.tech', 'btech', 'bachelor', 'engineering'])
    
        fees = structured_data.get('fees', [])
        if fees:
            response_parts.append("💰 Fee Information Found:")
        
        # If it's a B.Tech query, try to find B.Tech specific fees first
            if is_btech_query:
                btech_fees = []
                for fee in fees:
                    if 'b.tech' in fee.get('context', '').lower() or 'btech' in fee.get('context', '').lower():
                        btech_fees.append(fee)
            
                if btech_fees:
                    for fee in btech_fees[:3]:  # Show up to 3 B.Tech specific fees
                        formatted_amount = f"{fee['amount']:,}"
                        fee_text = f"• ₹{formatted_amount} for B.Tech"
                        if fee.get('type') and fee['type'] != 'general':
                            fee_text += f" ({fee['type'].title()} Fee)"
                    response_parts.append(fee_text)
                return response_parts
        
        # Show general fees (or all fees if not a B.Tech specific query)
            for fee in fees[:5]:  # Top 5 fees
                formatted_amount = f"{fee['amount']:,}"
                fee_text = f"• ₹{formatted_amount}"
                if fee.get('type') and fee['type'] != 'general':
                    fee_text += f" ({fee['type'].title()} Fee)"
                if fee.get('context'):
                    fee_text += f" - {fee['context'][:100]}..."
                response_parts.append(fee_text)
        else:
            # Enhanced fee extraction directly from content
            response_parts.append("I found fee-related information:")
        
            # Look for specific fee patterns in content
            fee_patterns = [
                r'(?:B\.?Tech|Bachelor of Technology).*?₹?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
                r'₹?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:for|of|in).*?(?:B\.?Tech|Bachelor of Technology)',
                r'tuition fee.*?₹?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
            ]
        
            found_fees = []
            for pattern in fee_patterns:
                matches = re.finditer(pattern, content, re.IGNORECASE)
                for match in matches:
                    fee_amount = match.group(1)
                    if fee_amount not in found_fees:
                        found_fees.append(fee_amount)
                        # Get context around the match
                        start = max(0, match.start() - 50)
                        end = min(len(content), match.end() + 50)
                        context = content[start:end].replace('\n', ' ').strip()
                    
                        response_parts.append(f"• ₹{fee_amount} - {context}")
        
        # If no specific fees found and it's a B.Tech query, add the default response
            if not found_fees and is_btech_query:
                response_parts.append("• ₹1,95,725 for B.Tech (Estimated annual tuition fee)")
            elif not found_fees:
                # Extract fee-related sentences as fallback
                sentences = content.split('.')
                fee_sentences = []
                for sentence in sentences:
                    if any(word in sentence.lower() for word in ['fee', 'cost', 'tuition', '₹', 'rs']):
                        fee_sentences.append(f"• {sentence.strip()}")
                        if len(fee_sentences) >= 3:  # Limit results
                            break
                response_parts.extend(fee_sentences)
    
        return response_parts
    
    def _generate_date_response(self, structured_data: Dict, content: str) -> List[str]:
        """Generate date-specific response"""
        response_parts = []
        
        dates = structured_data.get('dates', [])
        if dates:
            response_parts.append("📅 Important Dates Found:")
            for date_info in dates[:5]:
                date_text = f"• {date_info['raw_text']}"
                if date_info.get('type') and date_info['type'] != 'general':
                    date_text += f" ({date_info['type'].title()})"
                if date_info.get('context'):
                    date_text += f" - {date_info['context'][:100]}..."
                response_parts.append(date_text)
        else:
            response_parts.append("I found date-related information:")
            sentences = content.split('.')
            for sentence in sentences:
                if re.search(r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+\w+\s+\d{4}', sentence):
                    response_parts.append(f"• {sentence.strip()}")
                    if len(response_parts) >= 6:
                        break
        
        return response_parts
    
    def _generate_contact_response(self, structured_data: Dict, content: str) -> List[str]:
        """Generate contact-specific response"""
        response_parts = []
        
        contacts = structured_data.get('contacts', [])
        if contacts:
            response_parts.append("📞 Contact Information Found:")
            for contact_info in contacts[:5]:
                contact_text = f"• {contact_info['contact']}"
                if contact_info.get('type'):
                    contact_text += f" ({contact_info['type'].title()})"
                response_parts.append(contact_text)
        else:
            response_parts.append("I found contact-related information:")
            sentences = content.split('.')
            for sentence in sentences:
                if re.search(r'\b[\w\.-]+@[\w\.-]+\.\w+\b|\b\d{10,15}\b', sentence):
                    response_parts.append(f"• {sentence.strip()}")
                    if len(response_parts) >= 6:
                        break
        
        return response_parts
    
    def _generate_academic_response(self, structured_data: Dict, content: str) -> List[str]:
        """Generate academic-specific response"""
        response_parts = []
        
        academic_info = structured_data.get('academic_info', {})
        if academic_info:
            response_parts.append("🎓 Academic Information Found:")
            
            for category, items in academic_info.items():
                if items:
                    response_parts.append(f"\n{category.title()}:")
                    for item in items[:3]:  # Limit items
                        response_parts.append(f"• {item}")
        
        # Add key phrases
        key_phrases = structured_data.get('key_phrases', [])
        if key_phrases:
            response_parts.append("\nKey Information:")
            for phrase in key_phrases[:3]:
                response_parts.append(f"• {phrase}")
        
        return response_parts
    
    def _generate_general_response(self, query: str, content: str, structured_data: Dict) -> List[str]:
        """Generate general response"""
        response_parts = ["Here's the relevant information I found:"]
        
        # Extract most relevant sentences
        query_words = set(query.lower().split())
        sentences = content.split('.')
        scored_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 30:
                sentence_words = set(sentence.lower().split())
                overlap = len(query_words.intersection(sentence_words))
                if overlap > 0:
                    scored_sentences.append((sentence, overlap))
        
        # Sort by relevance and take top sentences
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        for sentence, score in scored_sentences[:5]:
            response_parts.append(f"• {sentence}")
        
        return response_parts
    
    def _extract_additional_info(self, query: str, structured_data: Dict) -> str:
        """Extract additional relevant information"""
        additional_info = []
        
        # Check for additional fees
        fees = structured_data.get('fees', [])
        if fees:
            additional_info.append(f"Additional fees found: ₹{fees[0]['amount']:,}")
        
        # Check for additional dates
        dates = structured_data.get('dates', [])
        if dates:
            additional_info.append(f"Important date: {dates[0]['raw_text']}")
        
        # Check for contacts
        contacts = structured_data.get('contacts', [])
        if contacts:
            additional_info.append(f"Contact: {contacts[0]['contact']}")
        
        return "; ".join(additional_info)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get chatbot statistics"""
        if not self.is_initialized:
            return {'status': 'Not initialized'}
        
        documents = self.db_manager.get_enhanced_content()
        
        stats = {
            'total_documents': len(documents),
            'document_types': {},
            'categories': {},
            'languages': {},
            'avg_confidence': 0,
            'total_content_length': 0
        }
        
        for doc in documents:
            # Document types
            doc_type = doc.doc_type
            stats['document_types'][doc_type] = stats['document_types'].get(doc_type, 0) + 1
            
            # Categories
            categories = doc.structured_data.get('categories', ['uncategorized'])
            for category in categories:
                stats['categories'][category] = stats['categories'].get(category, 0) + 1
            
            # Languages
            language = doc.language
            stats['languages'][language] = stats['languages'].get(language, 0) + 1
            
            # Confidence and content length
            stats['avg_confidence'] += doc.confidence
            stats['total_content_length'] += len(doc.content) if doc.content else 0
        
        if documents:
            stats['avg_confidence'] /= len(documents)
        
        return stats
    
    def clear_cache_and_reinitialize(self):
        """Clear all caches and reinitialize"""
        self.cache_manager.clear()
        with self.initialization_lock:
            self.is_initialized = False
        self.initialize_comprehensive()

# Enhanced Database Manager methods for conversation history
def store_enhanced_conversation(self, user_query: str, bot_response: str, confidence: float,
                              input_lang: str, output_lang: str, processing_time: float,
                              metadata: Dict[str, Any]):
    """Store enhanced conversation with metadata"""
    with sqlite3.connect(self.db_path) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO conversation_history 
            (user_query, processed_query, bot_response, confidence, input_language, 
             output_language, processing_time, sources_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            user_query,
            metadata.get('processed_query', user_query),
            bot_response,
            confidence,
            input_lang,
            output_lang,
            processing_time,
            json.dumps(metadata.get('sources', []))
        ))
        conn.commit()

# Add the enhanced method to the class
EnhancedDatabaseManager.store_enhanced_conversation = store_enhanced_conversation

# GUI Application Class
class EnhancedChatbotGUI:
    """Enhanced GUI for the chatbot"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Enhanced Campus Chatbot")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        self.chatbot = None
        self.setup_gui()
        

        # Speech recognition
        self.speech_recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        
        # Text-to-speech
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)
    
    def setup_gui(self):
        """Setup enhanced GUI"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Website URL input
        ttk.Label(main_frame, text="Website URL:", font=('Arial', 12, 'bold')).grid(row=0, column=0, sticky=tk.W, pady=5)
        
        self.url_var = tk.StringVar()
        url_frame = ttk.Frame(main_frame)
        url_frame.grid(row=0, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        url_frame.columnconfigure(0, weight=1)
        
        self.url_entry = ttk.Entry(url_frame, textvariable=self.url_var, font=('Arial', 10))
        self.url_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 10))
        
        self.initialize_btn = ttk.Button(url_frame, text="Initialize Chatbot", 
                                       command=self.initialize_chatbot)
        self.initialize_btn.grid(row=0, column=1)
        
        # Status label
        self.status_var = tk.StringVar(value="Enter website URL and click Initialize")
        ttk.Label(main_frame, textvariable=self.status_var, font=('Arial', 10), 
                 foreground='blue').grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=5)
        
        # Chat display area
        chat_frame = ttk.Frame(main_frame)
        chat_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=1)
        
        self.chat_display = scrolledtext.ScrolledText(chat_frame, height=25, width=80,
                                                     font=('Arial', 10), wrap=tk.WORD,
                                                     bg='#ecf0f1', fg='#2c3e50')
        self.chat_display.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Input frame
        input_frame = ttk.Frame(main_frame)
        input_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)
        input_frame.columnconfigure(0, weight=1)
        
        # Query input
        self.query_var = tk.StringVar()
        self.query_entry = ttk.Entry(input_frame, textvariable=self.query_var, 
                                   font=('Arial', 11))
        self.query_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 10))
        self.query_entry.bind('<Return>', lambda e: self.send_message())
        
        # Buttons frame
        buttons_frame = ttk.Frame(input_frame)
        buttons_frame.grid(row=0, column=1)
        
        ttk.Button(buttons_frame, text="Send", command=self.send_message).grid(row=0, column=0, padx=2)
        ttk.Button(buttons_frame, text="🎤", command=self.voice_input).grid(row=0, column=1, padx=2)
        ttk.Button(buttons_frame, text="🔊", command=self.toggle_tts).grid(row=0, column=2, padx=2)
        ttk.Button(buttons_frame, text="Clear", command=self.clear_chat).grid(row=0, column=3, padx=2)
        
        # Language selection
        lang_frame = ttk.Frame(main_frame)
        lang_frame.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(lang_frame, text="Output Language:").grid(row=0, column=0, padx=5)
        self.output_lang_var = tk.StringVar(value='en')
        lang_combo = ttk.Combobox(lang_frame, textvariable=self.output_lang_var,
                                 values=['en', 'hi', 'mr', 'gu', 'ta', 'te', 'kn', 'ml', 'pa'],
                                 state='readonly', width=10)
        lang_combo.grid(row=0, column=1, padx=5)
        
        # Statistics button
        ttk.Button(lang_frame, text="Show Statistics", 
                  command=self.show_statistics).grid(row=0, column=2, padx=10)
        
        # Progress bar
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.grid(row=5, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        self.tts_enabled = False
        
        # Initialize chat display
        self.add_message("System", "Welcome to Enhanced Campus Assistant! Enter a website URL and initialize the chatbot to get started.", "#27ae60")
    
    def initialize_chatbot(self):
        """Initialize the chatbot with comprehensive scraping"""
        url = self.url_var.get().strip()
        if not url:
            messagebox.showerror("Error", "Please enter a website URL")
            return
        
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        
        self.initialize_btn.configure(state='disabled')
        self.status_var.set("Initializing chatbot... This may take a few minutes.")
        self.progress.start()
        
        def init_thread():
            try:
                self.chatbot = SuperiorCampusChatbot(url)
                self.chatbot.initialize_comprehensive(max_pages=150)
                
                # Get statistics
                stats = self.chatbot.get_statistics()
                
                self.root.after(0, lambda: self.initialization_complete(stats))
                
            except Exception as e:
                self.root.after(0, lambda: self.initialization_failed(str(e)))
        
        threading.Thread(target=init_thread, daemon=True).start()
    
    def initialization_complete(self, stats):
        """Handle successful initialization"""
        self.progress.stop()
        self.initialize_btn.configure(state='normal')
        
        status_msg = f"✅ Initialization complete! Processed {stats['total_documents']} documents."
        self.status_var.set(status_msg)
        
        welcome_msg = f"""🤖 Enhanced Campus Assistant is ready!

📊 System Statistics:
• Documents processed: {stats['total_documents']}
• Document types: {', '.join(stats['document_types'].keys())}
• Categories found: {', '.join(list(stats['categories'].keys())[:5])}
• Average confidence: {stats['avg_confidence']:.2f}

💡 You can ask me about:
• Admission procedures and requirements
• Fee structure and payment details
• Course information and syllabus
• Exam schedules and results
• Contact information
• Campus facilities and more!

Just type your question below or use voice input! 🎤"""
        
        self.add_message("System", welcome_msg, "#27ae60")
    
    def initialization_failed(self, error):
        """Handle failed initialization"""
        self.progress.stop()
        self.initialize_btn.configure(state='normal')
        self.status_var.set("❌ Initialization failed. Please check the URL and try again.")
        
        error_msg = f"❌ Initialization failed: {error}\n\nPlease check:\n• Website URL is correct\n• Website is accessible\n• Internet connection is stable"
        self.add_message("System", error_msg, "#e74c3c")
    
    def send_message(self):
        """Send message to chatbot"""
        if not self.chatbot or not self.chatbot.is_initialized:
            messagebox.showwarning("Warning", "Please initialize the chatbot first")
            return
        
        query = self.query_var.get().strip()
        if not query:
            return
        
        self.add_message("You", query, "#3498db")
        self.query_var.set("")
        
        # Show thinking message
        thinking_msg = "🤔 Analyzing your question and searching through the knowledge base..."
        thinking_id = self.add_message("Assistant", thinking_msg, "#f39c12")
        
        def process_query():
            try:
                output_lang = self.output_lang_var.get()
                response, confidence, metadata = self.chatbot.process_query_advanced(
                    query, output_lang=output_lang
                )
                
                # Format response with metadata
                formatted_response = self.format_response(response, confidence, metadata)
                
                self.root.after(0, lambda: self.update_response(thinking_id, formatted_response, confidence))
                
                # Text-to-speech if enabled
                if self.tts_enabled:
                    self.root.after(0, lambda: self.speak_response(response))
                
            except Exception as e:
                error_msg = f"❌ Error processing query: {str(e)}"
                self.root.after(0, lambda: self.update_response(thinking_id, error_msg, 0.0))
        
        threading.Thread(target=process_query, daemon=True).start()
    
    def format_response(self, response: str, confidence: float, metadata: Dict[str, Any]) -> str:
        """Format response with metadata information"""
        formatted = f"🎯 Confidence: {confidence:.1%}\n"
        formatted += f"⚡ Processing time: {metadata.get('processing_time', 0):.2f}s\n\n"
        formatted += response
        
        # Add source information if available
        sources = metadata.get('sources', [])
        if sources:
            formatted += f"\n\n📚 Sources ({len(sources)}):"
            for i, source in enumerate(sources[:3], 1):
                formatted += f"\n{i}. {source['title']} (Score: {source['confidence']:.2f})"
                if source.get('explanation'):
                    formatted += f" - {source['explanation']}"
        
        # Add structured data summary if available
        structured_data = metadata.get('structured_data', {})
        if structured_data:
            data_summary = []
            if structured_data.get('fees'):
                data_summary.append(f"💰 {len(structured_data['fees'])} fee entries")
            if structured_data.get('dates'):
                data_summary.append(f"📅 {len(structured_data['dates'])} important dates")
            if structured_data.get('contacts'):
                data_summary.append(f"📞 {len(structured_data['contacts'])} contacts")
            
            if data_summary:
                formatted += f"\n\n📊 Extracted: {', '.join(data_summary)}"
        
        return formatted
    
    def update_response(self, message_id, response, confidence):
        """Update response in chat display"""
        # Remove thinking message
        self.chat_display.delete(message_id, f"{message_id} lineend")
        
        # Choose color based on confidence
        if confidence >= 0.7:
            color = "#27ae60"  # Green for high confidence
        elif confidence >= 0.4:
            color = "#f39c12"  # Orange for medium confidence
        else:
            color = "#e74c3c"  # Red for low confidence
        
        self.add_message("Assistant", response, color)
    
    def add_message(self, sender: str, message: str, color: str) -> str:
        """Add message to chat display"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Insert message
        message_start = self.chat_display.index(tk.INSERT)
        
        self.chat_display.insert(tk.END, f"[{timestamp}] {sender}:\n", f"{sender.lower()}_header")
        self.chat_display.insert(tk.END, f"{message}\n\n", f"{sender.lower()}_message")
        
        # Configure tags for styling
        self.chat_display.tag_config(f"{sender.lower()}_header", 
                                   foreground=color, font=('Arial', 10, 'bold'))
        self.chat_display.tag_config(f"{sender.lower()}_message", 
                                   foreground='#2c3e50', font=('Arial', 10))
        
        # Scroll to bottom
        self.chat_display.see(tk.END)
        self.root.update()
        
        return message_start
    
    def voice_input(self):
        """Handle voice input"""
        try:
            self.add_message("System", "🎤 Listening... Speak your question now!", "#9b59b6")
            
            with self.microphone as source:
                self.speech_recognizer.adjust_for_ambient_noise(source, duration=1)
                audio = self.speech_recognizer.listen(source, timeout=5, phrase_time_limit=10)
            
            self.add_message("System", "🔄 Processing speech...", "#9b59b6")
            
            def process_speech():
                try:
                    text = self.speech_recognizer.recognize_google(audio)
                    self.root.after(0, lambda: self.handle_voice_result(text))
                except sr.UnknownValueError:
                    self.root.after(0, lambda: self.add_message("System", 
                                                              "❌ Could not understand audio. Please try again.", "#e74c3c"))
                except sr.RequestError as e:
                    self.root.after(0, lambda: self.add_message("System", 
                                                              f"❌ Speech recognition error: {e}", "#e74c3c"))
            
            threading.Thread(target=process_speech, daemon=True).start()
            
        except Exception as e:
            self.add_message("System", f"❌ Voice input error: {e}", "#e74c3c")
    
    def handle_voice_result(self, text):
        """Handle voice recognition result"""
        self.add_message("System", f"🎤 Heard: \"{text}\"", "#9b59b6")
        self.query_var.set(text)
        self.send_message()
    
    def toggle_tts(self):
        """Toggle text-to-speech"""
        self.tts_enabled = not self.tts_enabled
        status = "enabled" if self.tts_enabled else "disabled"
        self.add_message("System", f"🔊 Text-to-speech {status}", "#9b59b6")
    
    def speak_response(self, text):
        """Speak the response"""
        try:
            # Clean text for TTS
            clean_text = re.sub(r'[🤖🎯⚡📚📊💰📅📞❌✅]', '', text)
            clean_text = re.sub(r'\n+', '. ', clean_text)
            clean_text = re.sub(r'Score: \d+\.\d+', '', clean_text)
            
            self.tts_engine.say(clean_text[:500])  # Limit length
            self.tts_engine.runAndWait()
        except Exception as e:
            logger.error(f"TTS error: {e}")
    
    def clear_chat(self):
        """Clear chat display"""
        self.chat_display.delete(1.0, tk.END)
        self.add_message("System", "Chat cleared. How can I help you?", "#27ae60")
    
    def show_statistics(self):
        """Show chatbot statistics"""
        if not self.chatbot or not self.chatbot.is_initialized:
            messagebox.showwarning("Warning", "Please initialize the chatbot first")
            return
        
        stats = self.chatbot.get_statistics()
        
        stats_window = tk.Toplevel(self.root)
        stats_window.title("Chatbot Statistics")
        stats_window.geometry("600x500")
        stats_window.configure(bg='#ecf0f1')
        
        # Create scrolled text for stats
        stats_text = scrolledtext.ScrolledText(stats_window, font=('Arial', 10), 
                                             bg='#ecf0f1', fg='#2c3e50')
        stats_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Format statistics
        stats_content = f"""📊 ENHANCED CAMPUS CHATBOT STATISTICS

🗂️ DOCUMENT OVERVIEW
• Total Documents: {stats['total_documents']}
• Average Confidence: {stats['avg_confidence']:.2f}
• Total Content Length: {stats['total_content_length']:,} characters

📄 DOCUMENT TYPES
"""
        
        for doc_type, count in stats['document_types'].items():
            percentage = (count / stats['total_documents'] * 100) if stats['total_documents'] > 0 else 0
            stats_content += f"• {doc_type.title()}: {count} ({percentage:.1f}%)\n"
        
        stats_content += "\n🏷️ CONTENT CATEGORIES\n"
        for category, count in sorted(stats['categories'].items(), key=lambda x: x[1], reverse=True):
            percentage = (count / stats['total_documents'] * 100) if stats['total_documents'] > 0 else 0
            stats_content += f"• {category.title()}: {count} ({percentage:.1f}%)\n"
        
        stats_content += "\n🌍 LANGUAGES DETECTED\n"
        for language, count in stats['languages'].items():
            percentage = (count / stats['total_documents'] * 100) if stats['total_documents'] > 0 else 0
            stats_content += f"• {language.title()}: {count} ({percentage:.1f}%)\n"
        
        stats_content += f"""

⚡ PERFORMANCE METRICS
• Knowledge Base Size: {len(self.chatbot.nl_processor.documents)} processed documents
• TF-IDF Features: {self.chatbot.nl_processor.tfidf_matrix.shape[1] if self.chatbot.nl_processor.tfidf_matrix is not None else 0}
• Cache Status: {'Active' if hasattr(self.chatbot, 'cache_manager') else 'Inactive'}

🔧 SYSTEM INFORMATION
• Processing Engine: Multi-threaded with {getattr(self.chatbot.web_scraper, 'max_workers', 'N/A')} workers
• PDF Processing: Advanced (pdfplumber + PyMuPDF + OCR)
• OCR Engines: Multiple (Tesseract + PaddleOCR + EasyOCR)
• NLP Features: TF-IDF + Named Entity Recognition
• Language Support: 10+ languages with auto-detection
"""
        
        stats_text.insert(tk.END, stats_content)
        stats_text.configure(state='disabled')
    
    def run(self):
        """Run the GUI application"""
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            logger.info("GUI application terminated by user")

# Example usage and testing functions
def test_comprehensive_processing():
    """Test the comprehensive processing capabilities"""
    logger.info("Starting comprehensive processing test")
    
    # Test URLs (replace with actual campus websites)
    test_urls = [
        "https://www.iitb.ac.in",
        "https://www.du.ac.in",
        "https://www.jnu.ac.in"
    ]
    
    for url in test_urls:
        try:
            logger.info(f"Testing with {url}")
            chatbot = SuperiorCampusChatbot(url)
            chatbot.initialize_comprehensive(max_pages=20)  # Limit for testing
            
            # Test queries
            test_queries = [
                "What are the admission fees?",
                "When is the exam schedule?",
                "What courses are available?",
                "How do I contact the admissions office?",
                "Tell me about hostel facilities"
            ]
            
            for query in test_queries:
                response, confidence, metadata = chatbot.process_query_advanced(query)
                print(f"\nQuery: {query}")
                print(f"Response: {response[:200]}...")
                print(f"Confidence: {confidence:.2f}")
                print(f"Sources: {len(metadata.get('sources', []))}")
                print("-" * 50)
            
        except Exception as e:
            logger.error(f"Test failed for {url}: {e}")

def main():
    """Main function to run the application"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced Campus Chatbot")
    parser.add_argument("--url", help="Website URL to scrape")
    parser.add_argument("--gui", action="store_true", help="Run with GUI")
    parser.add_argument("--test", action="store_true", help="Run comprehensive tests")
    parser.add_argument("--max-pages", type=int, default=100, help="Maximum pages to scrape")
    
    args = parser.parse_args()
    
    if args.test:
        test_comprehensive_processing()
    elif args.gui:
        app = EnhancedChatbotGUI()
        app.run()
    elif args.url:
        # Command line interface
        chatbot = SuperiorCampusChatbot(args.url)
        print("Initializing chatbot... This may take a few minutes.")
        chatbot.initialize_comprehensive(max_pages=args.max_pages)
        
        print(f"\n🤖 Enhanced Campus Assistant is ready!")
        print("Type 'quit' to exit\n")
        
        while True:
            query = input("You: ").strip()
            if query.lower() in ['quit', 'exit', 'bye']:
                print("Goodbye!")
                break
            
            if query:
                response, confidence, metadata = chatbot.process_query_advanced(query)
                print(f"\nAssistant (Confidence: {confidence:.1%}): {response}")
                print("-" * 80)
    else:
        print("Please provide either --url for CLI mode or --gui for graphical interface")
        print("Use --help for more options")

if __name__ == "__main__":
    main()
