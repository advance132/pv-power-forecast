"""数据库初始化脚本
阶段 3.1: 基础设施与环境配置
用于手动创建/重置数据库表结构
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from src.web.app import app, db

print("=" * 60)
print("Database Initialization")
print("=" * 60)

with app.app_context():
    # Drop all tables (if exists) and recreate
    # WARNING: This will DELETE ALL EXISTING DATA
    confirm = input("Drop existing tables and recreate? [y/N]: ")
    
    if confirm.lower() == 'y':
        db.drop_all()
        print("[DB] All tables dropped.")
    
    db.create_all()
    print("[DB] Tables created successfully:")
    
    # List tables
    tables = db.engine.table_names()
    for table in tables:
        print(f"   - {table}")
    
    print("\nDatabase initialized at:", app.config['SQLALCHEMY_DATABASE_URI'])
    print("Done.")
