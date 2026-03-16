# Conversation History (MySQL)

import os
import time
import uuid
import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta

import pymysql
from pymysql.cursors import DictCursor

from rag import config as cfg

logger = logging.getLogger(__name__)

# DB Config
DB_CONFIG = {
    'host': os.getenv('DB_HOST', '127.0.0.1'),
    'port': int(os.getenv('DB_PORT', '3306')),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASS', ''),
    'database': os.getenv('DB_NAME', 'chatbot'),
    'charset': 'utf8mb4',
    'cursorclass': DictCursor,
}

# Settings
MAX_HISTORY_TURNS = int(os.getenv('MAX_HISTORY_TURNS', '5'))  # Max pairs of Q&A to remember
HISTORY_TTL_HOURS = int(os.getenv('HISTORY_TTL_HOURS', '24'))  # Expire after 24 hours


def get_connection():
    """Get connection."""
    return pymysql.connect(**DB_CONFIG)


def init_database():
    """Init tables."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            # Create conversations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id VARCHAR(64) PRIMARY KEY,
                    platform VARCHAR(20) NOT NULL,
                    user_id VARCHAR(100),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    INDEX idx_platform_user (platform, user_id),
                    INDEX idx_updated (updated_at)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            
            # Create messages table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    conversation_id VARCHAR(64) NOT NULL,
                    role ENUM('user', 'assistant') NOT NULL,
                    content TEXT NOT NULL,
                    vote TINYINT DEFAULT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                    INDEX idx_conv_time (conversation_id, created_at)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)

            # Migrasi: tambahkan kolom vote jika tabel sudah ada tanpa kolom tersebut
            try:
                cursor.execute("""
                    ALTER TABLE conversation_messages
                    ADD COLUMN IF NOT EXISTS vote TINYINT DEFAULT NULL
                """)
            except Exception:
                pass  # MySQL < 8.0 tidak support IF NOT EXISTS pada ALTER COLUMN
            
        conn.commit()
        logger.info("Conversation tables initialized")
    except Exception as e:
        logger.error(f"Failed to init conversation tables: {e}")
        raise
    finally:
        conn.close()


def get_or_create_conversation(platform: str, user_id: str) -> str:
    """Get/Create conversation."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            # Look for recent conversation
            cutoff = datetime.now() - timedelta(hours=HISTORY_TTL_HOURS)
            cursor.execute("""
                SELECT id FROM conversations 
                WHERE platform = %s AND user_id = %s AND updated_at > %s
                ORDER BY updated_at DESC LIMIT 1
            """, (platform, user_id, cutoff))
            
            row = cursor.fetchone()
            if row:
                return row['id']
            
            # Create new conversation
            conv_id = f"{platform}_{user_id}_{uuid.uuid4().hex[:8]}"
            cursor.execute("""
                INSERT INTO conversations (id, platform, user_id)
                VALUES (%s, %s, %s)
            """, (conv_id, platform, user_id))
            conn.commit()
            
            logger.info(f"Created new conversation: {conv_id}")
            return conv_id
            
    finally:
        conn.close()


def add_message(conversation_id: str, role: str, content: str) -> int:
    """Add message."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                INSERT INTO conversation_messages (conversation_id, role, content)
                VALUES (%s, %s, %s)
            """, (conversation_id, role, content))
            
            message_id = cursor.lastrowid
            
            # Update conversation timestamp
            cursor.execute("""
                UPDATE conversations SET updated_at = NOW() WHERE id = %s
            """, (conversation_id,))
            
        conn.commit()
        return message_id
    finally:
        conn.close()


def get_history(conversation_id: str, max_turns: int = None) -> List[Dict]:
    """Get history (N turns)."""
    if max_turns is None:
        max_turns = MAX_HISTORY_TURNS
    
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            # Get last N*2 messages (each turn = 1 user + 1 assistant)
            cursor.execute("""
                SELECT role, content FROM (
                    SELECT id, role, content, created_at
                    FROM conversation_messages
                    WHERE conversation_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                ) sub ORDER BY created_at ASC, id ASC
            """, (conversation_id, max_turns * 2))
            
            return list(cursor.fetchall())
    finally:
        conn.close()


def clear_conversation(conversation_id: str):
    """Clear conversation."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                DELETE FROM conversation_messages WHERE conversation_id = %s
            """, (conversation_id,))
        conn.commit()
        logger.info(f"Cleared conversation: {conversation_id}")
    finally:
        conn.close()


def clear_user_history(platform: str, user_id: str):
    """Clear user history."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                DELETE FROM conversations WHERE platform = %s AND user_id = %s
            """, (platform, user_id))
        conn.commit()
        logger.info(f"Cleared all conversations for {platform}/{user_id}")
    finally:
        conn.close()


def cleanup_old_conversations():
    """Cleanup old."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cutoff = datetime.now() - timedelta(hours=HISTORY_TTL_HOURS)
            cursor.execute("""
                DELETE FROM conversations WHERE updated_at < %s
            """, (cutoff,))
            deleted = cursor.rowcount
        conn.commit()
        if deleted > 0:
            logger.info(f"Cleaned up {deleted} old conversations")
    finally:
        conn.close()


def get_user_sessions(platform: str, user_id: str) -> List[Dict]:
    """Get sessions."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            # Optimasi: gunakan JOIN + subquery agregasi sekali jalan,
            # bukan correlated subquery per-row (lebih efisien untuk banyak sesi)
            cursor.execute("""
                SELECT c.id, c.created_at, c.updated_at,
                       fm.content AS first_message,
                       COALESCE(mc.message_count, 0) AS message_count
                FROM conversations c
                LEFT JOIN (
                    SELECT m1.conversation_id, m1.content
                    FROM conversation_messages m1
                    INNER JOIN (
                        SELECT conversation_id, MIN(id) AS min_id
                        FROM conversation_messages
                        WHERE role = 'user'
                        GROUP BY conversation_id
                    ) earliest ON m1.id = earliest.min_id
                ) fm ON fm.conversation_id = c.id
                LEFT JOIN (
                    SELECT conversation_id, COUNT(*) AS message_count
                    FROM conversation_messages
                    GROUP BY conversation_id
                ) mc ON mc.conversation_id = c.id
                WHERE c.platform = %s AND c.user_id = %s
                ORDER BY c.updated_at DESC
                LIMIT 50
            """, (platform, user_id))
            rows = cursor.fetchall()
            result = []
            for row in rows:
                result.append({
                    'id': row['id'],
                    'created_at': row['created_at'].isoformat() if row['created_at'] else '',
                    'updated_at': row['updated_at'].isoformat() if row['updated_at'] else '',
                    'preview': (row['first_message'] or 'Chat baru')[:80],
                    'message_count': row['message_count'] or 0,
                })
            return result
    finally:
        conn.close()


def create_new_conversation(platform: str, user_id: str) -> str:
    """Create conversation."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            conv_id = f"{platform}_{uuid.uuid4().hex[:12]}"
            cursor.execute("""
                INSERT INTO conversations (id, platform, user_id)
                VALUES (%s, %s, %s)
            """, (conv_id, platform, user_id))
            conn.commit()
            logger.info(f"Created new conversation: {conv_id}")
            return conv_id
    finally:
        conn.close()


def get_full_history(conversation_id: str) -> List[Dict]:
    """Get full history."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT id, role, content, vote, created_at
                FROM conversation_messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC, id ASC
            """, (conversation_id,))
            rows = cursor.fetchall()
            result = []
            for row in rows:
                result.append({
                    'id': row['id'],
                    'role': row['role'],
                    'content': row['content'],
                    'vote': row.get('vote'),
                    'created_at': row['created_at'].isoformat() if row['created_at'] else '',
                })
            return result
    finally:
        conn.close()


def format_history_for_prompt(history: List[Dict], max_chars: int = 1500) -> str:
    """Format for prompt."""
    if not history:
        return ""
    
    lines = ["Riwayat percakapan sebelumnya:"]
    total_chars = len(lines[0])
    
    for msg in history:
        role_label = "User" if msg['role'] == 'user' else "Asisten"
        line = f"{role_label}: {msg['content']}"
        
        if total_chars + len(line) > max_chars:
            break
            
        lines.append(line)
        total_chars += len(line)
    
    lines.append("---")
    return "\n".join(lines)


def format_history_for_openrouter(history: List[Dict]) -> List[Dict]:
    """Format for API."""
    messages = []
    for msg in history:
        messages.append({
            "role": msg['role'],
            "content": msg['content']
        })
    return messages


def is_conversation_owned_by_user(conversation_id: str, platform: str, user_id: str) -> bool:
    """Check whether conversation belongs to the given platform/user."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT 1
                FROM conversations
                WHERE id = %s AND platform = %s AND user_id = %s
                LIMIT 1
            """, (conversation_id, platform, user_id))
            return cursor.fetchone() is not None
    finally:
        conn.close()


def get_full_history_owned(conversation_id: str, platform: str, user_id: str) -> Optional[List[Dict]]:
    """Get full history only if conversation is owned by user."""
    if not is_conversation_owned_by_user(conversation_id, platform, user_id):
        return None
    return get_full_history(conversation_id)


def delete_conversation_owned(conversation_id: str, platform: str, user_id: str) -> bool:
    """Delete conversation and messages if owned by user."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                DELETE FROM conversations
                WHERE id = %s AND platform = %s AND user_id = %s
            """, (conversation_id, platform, user_id))
            deleted = cursor.rowcount > 0
        conn.commit()
        return deleted
    finally:
        conn.close()


def is_message_owned_by_user(message_id: int, platform: str, user_id: str) -> bool:
    """Check whether message belongs to a conversation owned by user."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT 1
                FROM conversation_messages m
                JOIN conversations c ON c.id = m.conversation_id
                WHERE m.id = %s AND c.platform = %s AND c.user_id = %s
                LIMIT 1
            """, (message_id, platform, user_id))
            return cursor.fetchone() is not None
    finally:
        conn.close()
