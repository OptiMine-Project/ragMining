# Input Validation for Mining AI API
"""
Input validation and sanitization for API requests.
Prevents:
- SQL injection
- XSS attacks
- Overly long inputs
- Invalid characters
"""

import re
from typing import Optional, List, Any
from pydantic import BaseModel, Field, field_validator, model_validator
from fastapi import HTTPException, status


# =============================================================================
# Configuration
# =============================================================================
MAX_MESSAGE_LENGTH = 5000
MAX_PROMPT_LENGTH = 2000
MAX_CONTEXT_LENGTH = 10000
MAX_HISTORY_MESSAGES = 20
MIN_MESSAGE_LENGTH = 1

# SQL injection patterns
SQL_PATTERNS = [
    r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|EXEC|UNION|TRUNCATE)\b)",
    r"(--|;|\/\*|\*\/|@@|@)",
    r"(\bOR\b\s+\d+\s*=\s*\d+)",
    r"(\bAND\b\s+\d+\s*=\s*\d+)",
    r"('|\"|`)\s*(OR|AND)\s*('|\"|`)",
]

# XSS patterns
XSS_PATTERNS = [
    r"<script[^>]*>",
    r"javascript:",
    r"on\w+\s*=",
    r"<iframe[^>]*>",
]


# =============================================================================
# Validation Functions
# =============================================================================

def sanitize_text(text: str) -> str:
    """
    Sanitize text input by removing potentially dangerous characters.
    """
    if text is None:
        return ""
    
    # Remove null bytes
    text = text.replace('\x00', '')
    
    # Limit length
    if len(text) > MAX_MESSAGE_LENGTH:
        text = text[:MAX_MESSAGE_LENGTH]
    
    return text.strip()


def check_sql_injection(text: str) -> bool:
    """
    Check if text contains SQL injection patterns.
    Returns True if suspicious.
    """
    if not text:
        return False
    
    text_upper = text.upper()
    for pattern in SQL_PATTERNS:
        if re.search(pattern, text_upper, re.IGNORECASE):
            return True
    return False


def check_xss(text: str) -> bool:
    """
    Check if text contains XSS patterns.
    Returns True if suspicious.
    """
    if not text:
        return False
    
    for pattern in XSS_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def validate_message(message: str, field_name: str = "message") -> str:
    """
    Validate and sanitize a message field.
    Raises HTTPException if invalid.
    """
    if not message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_name} cannot be empty"
        )
    
    message = sanitize_text(message)
    
    if len(message) < MIN_MESSAGE_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_name} is too short (min {MIN_MESSAGE_LENGTH} characters)"
        )
    
    if len(message) > MAX_MESSAGE_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_name} is too long (max {MAX_MESSAGE_LENGTH} characters)"
        )
    
    if check_sql_injection(message):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid characters detected in {field_name}"
        )
    
    if check_xss(message):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid content detected in {field_name}"
        )
    
    return message


def validate_prompt(prompt: Optional[str]) -> Optional[str]:
    """Validate optional prompt field."""
    if prompt is None:
        return None
    return validate_message(prompt, "prompt")


# =============================================================================
# Validated Pydantic Models
# =============================================================================

class ValidatedChatMessage(BaseModel):
    """Chat message with validation."""
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)
    
    @field_validator('content')
    @classmethod
    def validate_content(cls, v):
        v = sanitize_text(v)
        if check_sql_injection(v) or check_xss(v):
            raise ValueError("Invalid content detected")
        return v


class ValidatedRAGChatRequest(BaseModel):
    """RAG Chat request with full validation."""
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)
    conversation_history: Optional[List[ValidatedChatMessage]] = Field(
        default=None, max_length=MAX_HISTORY_MESSAGES
    )
    include_rag_context: bool = Field(default=True)
    
    @field_validator('message')
    @classmethod
    def validate_message(cls, v):
        v = sanitize_text(v)
        if len(v) < MIN_MESSAGE_LENGTH:
            raise ValueError(f"Message too short (min {MIN_MESSAGE_LENGTH})")
        if check_sql_injection(v) or check_xss(v):
            raise ValueError("Invalid content detected in message")
        return v
    
    @model_validator(mode='after')
    def check_history_length(self):
        if self.conversation_history and len(self.conversation_history) > MAX_HISTORY_MESSAGES:
            self.conversation_history = self.conversation_history[-MAX_HISTORY_MESSAGES:]
        return self


class ValidatedAutoRecommendRequest(BaseModel):
    """Auto-recommend request with validation."""
    user_prompt: Optional[str] = Field(default=None, max_length=MAX_PROMPT_LENGTH)
    additional_context: Optional[str] = Field(default=None, max_length=MAX_CONTEXT_LENGTH)
    
    @field_validator('user_prompt', 'additional_context')
    @classmethod
    def validate_text_fields(cls, v):
        if v is None:
            return v
        v = sanitize_text(v)
        if check_sql_injection(v) or check_xss(v):
            raise ValueError("Invalid content detected")
        return v


# =============================================================================
# Middleware-style Validation
# =============================================================================

def validate_request_body(body: dict, max_size: int = 100000) -> dict:
    """
    Validate entire request body.
    Called before processing.
    """
    import json
    
    # Check body size
    body_str = json.dumps(body)
    if len(body_str) > max_size:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Request body too large (max {max_size} bytes)"
        )
    
    return body


# =============================================================================
# Helper decorators
# =============================================================================

def validate_input(func):
    """Decorator to validate common input fields."""
    async def wrapper(*args, **kwargs):
        # Validate any 'message' field
        if 'message' in kwargs:
            kwargs['message'] = validate_message(kwargs['message'])
        
        # Validate any 'prompt' field
        if 'prompt' in kwargs:
            kwargs['prompt'] = validate_prompt(kwargs['prompt'])
        
        return await func(*args, **kwargs)
    return wrapper


# =============================================================================
# Test
# =============================================================================
if __name__ == "__main__":
    print("=== Input Validation Test ===\n")
    
    # Test valid inputs
    print("1. Valid inputs:")
    valid_texts = [
        "Bagaimana kondisi jalan?",
        "Cuaca hari ini cerah dengan suhu 28°C",
        "Excavator EQ001 maintenance",
    ]
    for text in valid_texts:
        result = validate_message(text)
        print(f"  ✓ '{text[:30]}...' -> OK")
    
    # Test SQL injection detection
    print("\n2. SQL injection detection:")
    sql_tests = [
        "'; DROP TABLE users; --",
        "1 OR 1=1",
        "SELECT * FROM passwords",
        "admin'--",
    ]
    for text in sql_tests:
        is_sql = check_sql_injection(text)
        print(f"  {'✓ BLOCKED' if is_sql else '✗ MISSED'}: '{text}'")
    
    # Test XSS detection
    print("\n3. XSS detection:")
    xss_tests = [
        "<script>alert('xss')</script>",
        "javascript:void(0)",
        "<img onerror='alert(1)'>",
    ]
    for text in xss_tests:
        is_xss = check_xss(text)
        print(f"  {'✓ BLOCKED' if is_xss else '✗ MISSED'}: '{text}'")
    
    # Test length limits
    print("\n4. Length validation:")
    long_text = "A" * 6000
    try:
        validate_message(long_text)
        print("  ✗ Should have rejected long text")
    except HTTPException as e:
        print(f"  ✓ Rejected: {e.detail}")
    
    print("\n=== Validation Test Complete ===")
