from sqlalchemy import Column, Integer, String
from .database import Base

class User(Base):
    __tablename__ = "users_qc"
    __table_args__ = {"schema": "dashboard"}
    
    id = Column(Integer, primary_key=True, index=True)
    nip = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(128), nullable=False)
    password_hash = Column(String(255), nullable=False)
    
# kalo pakai seed
    
# from sqlalchemy import Column, Integer, String
# from .database import Base

# class User(Base):
#     __tablename__ = "users"
#     id = Column(Integer, primary_key=True, index=True)
#     nip = Column(String, unique=True, index=True, nullable=False)
#     name = Column(String, nullable=False)
#     password_hash = Column(String, nullable=False)
