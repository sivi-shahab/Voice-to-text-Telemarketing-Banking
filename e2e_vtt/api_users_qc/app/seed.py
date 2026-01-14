from sqlalchemy.orm import Session
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert  # penting: pakai alias
from .models import User
from .security import hash_password

# TMS2 DI BAWAH INI adalah password awal
SEED = [
    {"nip": "H21120266", "name": "ADITYA PURNAYUDHA",     "tms2": "adityap801"},
    {"nip": "H24090004", "name": "BAYU WIRAWAN PUTRA",    "tms2": "raba729"},
    {"nip": "H24050018", "name": "ELISA TRININGTIAS",     "tms2": "tias729"},
    {"nip": "H24070042", "name": "GARRY HARMANOV",        "tms2": "novgar729"},
    {"nip": "H24050038", "name": "HERDIANSYAH RAMADHAN",  "tms2": "adhan801"},
    {"nip": "H22070524", "name": "NURIMAN",               "tms2": "nuriman801"},
    {"nip": "H24070001", "name": "SRI ENDAH WIDYAASTUTI", "tms2": "tiwid729"},
    {"nip": "H22090631", "name": "ESRA SINAGA",           "tms2": "esra801"},
    {"nip": "H24011002", "name": "MUHAMMAD YUSUP",        "tms2": "yus801"},
    {"nip": "H23090023", "name": "DIAN BHEKTI AMALINA",   "tms2": "dianb729"},
    {"nip": "16043189",  "name": "YAYAN AMARTA",          "tms2": "yayan801"},
    {"nip": "22050660",  "name": "USER ADMIN",            "tms2": "admin123"},
    {"nip": "18121250",  "name": "IFANA OKTARIA",         "tms2": "ifo250"},
    {"nip": "21060814",  "name": "DHEA KUMARING TYAS",    "tms2": "dhea814"},

]

# def ensure_seed(db: Session):
#     for r in SEED:
#         row = db.query(User).filter(User.nip == r["nip"]).first()
#         if not row:
#             db.add(User(
#                 nip=r["nip"],
#                 name=r["name"],
#                 password_hash=hash_password(r["tms2"]),  # hash TMS2
#             ))
#     db.commit()


def ensure_seed(db: Session) -> dict:
    """Upsert SEED:
       - Insert jika NIP belum ada
       - Update name & password_hash jika NIP sudah ada
       Catatan: butuh UNIQUE/PK di kolom User.nip untuk Postgres upsert.
    """
    # siapkan rows
    rows = [{
        "nip": r["nip"].strip(),
        "name": r["name"].strip(),
        "password_hash": hash_password(r["tms2"]),
    } for r in SEED]

    dialect = db.bind.dialect.name if db.bind is not None else ""

    if dialect == "postgresql":
        # --- Postgres: pakai ON CONFLICT DO UPDATE ---
        stmt = pg_insert(User).values(rows)
        # PAKAI stmt.excluded.*, bukan insert.excluded.*
        stmt = stmt.on_conflict_do_update(
            index_elements=[User.nip],  # pastikan ada unique/PK di kolom nip
            set_={
                "name": stmt.excluded.name,
                "password_hash": stmt.excluded.password_hash,
            },
        )
        result = db.execute(stmt)
        db.commit()
        affected = getattr(result, "rowcount", None)
        return {"affected": affected, "seed_count": len(rows), "dialect": dialect}
    else:
        # --- Fallback non-Postgres: update-or-insert manual (idempoten) ---
        existing = {nip: (name, pwd) for nip, name, pwd in db.execute(
            select(User.nip, User.name, User.password_hash)
        ).all()}

        to_add, changed = [], 0
        for r in rows:
            nip = r["nip"]
            if nip in existing:
                user = db.query(User).filter(User.nip == nip).first()
                if user is None:
                    # very rare race; treat as add
                    to_add.append(User(**r))
                else:
                    if user.name != r["name"] or user.password_hash != r["password_hash"]:
                        user.name = r["name"]
                        user.password_hash = r["password_hash"]
                        changed += 1
            else:
                to_add.append(User(**r))

        if to_add:
            db.add_all(to_add)
        if to_add or changed:
            db.commit()

        return {"inserted": len(to_add), "updated": changed, "seed_count": len(rows), "dialect": dialect}
