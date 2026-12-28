"""Testler gerçek veritabanına veya Supabase projesine bağlanmaz."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.update(
    SECRET_KEY='test',
    DATABASE_URL='sqlite:///:memory:',
    SUPABASE_URL='http://localhost:54321',
    SUPABASE_KEY='test.test.test',
    DOCTOR_CODE='test-kodu',
)
