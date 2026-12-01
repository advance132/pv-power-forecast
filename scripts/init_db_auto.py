"""数据库初始化脚本 - 自动模式 (无交互)
阶段 3.1: 基础设施与环境配置
直接创建/重置数据库表结构，无需人工确认
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from src.web.app import app, db

print("=" * 60)
print("Database Initialization (Auto Mode)")
print("=" * 60)

t_start = time.time()

with app.app_context():
    # Drop all tables and recreate
    print("[DB] Dropping existing tables...")
    db.drop_all()
    
    print("[DB] Creating new tables...")
    db.create_all()
    
    # List tables
    tables = db.engine.table_names()
    print(f"[DB] {len(tables)} tables created successfully:")
    for table in tables:
        print(f"   - {table}")
    
    elapsed = time.time() - t_start
    print(f"\n[INFO] Database initialized in {elapsed:.2f}s")
    print(f"[INFO] Location: {app.config['SQLALCHEMY_DATABASE_URI']}")
    print("Done.")
