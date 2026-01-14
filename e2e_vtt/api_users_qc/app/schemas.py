from typing import Optional, List
from pydantic import BaseModel
from datetime import datetime

class LoginRequest(BaseModel):
    nip: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int

class MeResponse(BaseModel):
    nip: str
    name: str
# Tickets
class Ticket(BaseModel):
    julian_mis_date: Optional[int] = None
    id: str
    tiket_id: Optional[str] = None
    file_path: Optional[str] = None
    campaign: Optional[str] = None
    agent_id: Optional[str] = None
    status: Optional[str] = None
    created_by: Optional[str] = None
    created_time: Optional[datetime] = None  # ubah ke str jika di DB berupa text
    a_number: Optional[str] = None
    context: Optional[str] = None

class TicketList(BaseModel):
    total: int
    items: List[Ticket]