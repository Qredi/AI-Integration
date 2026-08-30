from app.repositories.qris_transaction_repository import QrisTransactionRepository
from app.database import SessionLocal  # adjust to your actual module

db = SessionLocal()

from app.models import QrisTransaction  # adjust import to your actual model location

any_txn = db.query(QrisTransaction).first()
user_id = any_txn.user_id
print(user_id)

repo = QrisTransactionRepository(db)
sample = repo.get_by_user(user_id, limit=1)[0]
print(type(sample.transaction_type), repr(sample.transaction_type))