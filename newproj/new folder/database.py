import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).parent / 'predictions.db'

class PredictionDatabase:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._create_table()

    def _create_table(self):
        create_sql = '''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                location TEXT NOT NULL,
                crime_type TEXT NOT NULL,
                crime_hour INTEGER NOT NULL,
                crime_day_of_week TEXT NOT NULL,
                crime_month INTEGER NOT NULL,
                crime_day INTEGER NOT NULL,
                predicted_label TEXT NOT NULL,
                predicted_value INTEGER NOT NULL,
                notes TEXT
            )
        '''
        with self.connection:
            self.connection.execute(create_sql)

    def insert_prediction(
        self,
        location: str,
        crime_type: str,
        crime_hour: int,
        crime_day_of_week: str,
        crime_month: int,
        crime_day: int,
        predicted_label: str,
        predicted_value: int,
        notes: str = None,
    ):
        timestamp = datetime.now().isoformat(sep=' ', timespec='seconds')
        insert_sql = '''
            INSERT INTO predictions (
                timestamp, location, crime_type, crime_hour,
                crime_day_of_week, crime_month, crime_day,
                predicted_label, predicted_value, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        '''
        with self.connection:
            self.connection.execute(
                insert_sql,
                (
                    timestamp,
                    location,
                    crime_type,
                    crime_hour,
                    crime_day_of_week,
                    crime_month,
                    crime_day,
                    predicted_label,
                    predicted_value,
                    notes,
                ),
            )

    def fetch_recent(self, limit: int = 6):
        query = f'''
        SELECT * FROM predictions
        WHERE notes IS NULL OR notes != 'streamlit'
        ORDER BY timestamp DESC
        LIMIT {limit}
    '''
        cursor = self.connection.execute(query)  # ❗ no (limit,)
        return [dict(row) for row in cursor.fetchall()]

    def fetch_all(self):
        query = '''
            SELECT * FROM predictions ORDER BY id DESC'''
        cursor = self.connection.execute(query)
        return [dict(row) for row in cursor.fetchall()]
