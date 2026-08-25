"""
Database — SQLite storage for customer and vehicle data.

Tables:
- customers: Customer contact info
- vehicles: Vehicle details (VIN, year, model, engine, trans, etc.)
- builds: Hardware configuration (cam, heads, power adder, fuel, etc.)
- revisions: Calibration revision tracking
- logs: Uploaded datalog metadata
- pulls: Detected WOT pulls
- dyno_runs: Dyno results
"""

import sqlite3
import json
import os
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
from datetime import datetime


DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "hh_tuner.db")


def get_db_path() -> str:
    """Get the database path, creating directory if needed."""
    db_path = os.path.abspath(DEFAULT_DB_PATH)
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    return db_path


def init_db(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Initialize database with all tables."""
    if db_path is None:
        db_path = get_db_path()

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT,
            email TEXT,
            country TEXT,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS vehicles (
            vehicle_id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER,
            vin TEXT UNIQUE,
            year INTEGER,
            make TEXT DEFAULT 'Dodge',
            model TEXT,
            engine TEXT,
            transmission TEXT,
            differential_ratio REAL,
            tire_diameter REAL,
            fuel TEXT,
            power_adder TEXT,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        CREATE TABLE IF NOT EXISTS builds (
            build_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER NOT NULL,
            compression REAL,
            camshaft TEXT,
            heads TEXT,
            intake_manifold TEXT,
            headers TEXT,
            exhaust TEXT,
            supercharger TEXT,
            pulley_upper TEXT,
            pulley_lower TEXT,
            methanol TEXT,
            nitrous TEXT,
            fuel_pumps TEXT,
            injectors TEXT,
            estimated_weight REAL,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id)
        );

        CREATE TABLE IF NOT EXISTS revisions (
            revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER NOT NULL,
            build_id INTEGER,
            revision_number TEXT NOT NULL,
            date TEXT,
            notes TEXT,
            what_changed TEXT,
            why_changed TEXT,
            result TEXT,
            status TEXT DEFAULT 'ACTIVE',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id),
            FOREIGN KEY (build_id) REFERENCES builds(build_id)
        );

        CREATE TABLE IF NOT EXISTS logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            revision_id INTEGER,
            vehicle_id INTEGER NOT NULL,
            filename TEXT,
            file_size INTEGER,
            date TEXT,
            row_count INTEGER,
            column_count INTEGER,
            sample_rate REAL,
            conditions TEXT,
            weather_temp REAL,
            weather_pressure REAL,
            weather_humidity REAL,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (revision_id) REFERENCES revisions(revision_id),
            FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id)
        );

        CREATE TABLE IF NOT EXISTS pulls (
            pull_id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_id INTEGER NOT NULL,
            pull_number INTEGER,
            gear INTEGER,
            start_rpm REAL,
            end_rpm REAL,
            duration_sec REAL,
            peak_boost REAL,
            max_kr REAL,
            lambda_avg REAL,
            lambda_leanest REAL,
            fuel_pressure_start REAL,
            fuel_pressure_min REAL,
            injector_duty_peak REAL,
            is_wot INTEGER DEFAULT 1,
            FOREIGN KEY (log_id) REFERENCES logs(log_id)
        );

        CREATE TABLE IF NOT EXISTS dyno_runs (
            dyno_id INTEGER PRIMARY KEY AUTOINCREMENT,
            revision_id INTEGER,
            whp REAL,
            wtq REAL,
            boost REAL,
            afr REAL,
            dyno_type TEXT,
            date TEXT,
            FOREIGN KEY (revision_id) REFERENCES revisions(revision_id)
        );

        CREATE TABLE IF NOT EXISTS channel_mappings (
            mapping_id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_name TEXT NOT NULL,
            hh_name TEXT NOT NULL,
            UNIQUE(original_name, hh_name)
        );
    """)

    conn.commit()
    return conn


class Database:
    """High-level database operations."""

    def __init__(self, db_path: Optional[str] = None):
        self.conn = init_db(db_path)

    def close(self):
        self.conn.close()

    # === Customers ===
    def add_customer(self, name: str, phone: str = None, email: str = None,
                     country: str = None, notes: str = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO customers (name, phone, email, country, notes) VALUES (?, ?, ?, ?, ?)",
            (name, phone, email, country, notes),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_customers(self) -> List[Dict]:
        rows = self.conn.execute("SELECT * FROM customers ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def get_customer(self, customer_id: int) -> Optional[Dict]:
        row = self.conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
        return dict(row) if row else None

    # === Vehicles ===
    def add_vehicle(self, vin: str, year: int, model: str, engine: str,
                    transmission: str = None, customer_id: int = None, **kwargs) -> int:
        cur = self.conn.execute(
            """INSERT INTO vehicles 
            (vin, year, make, model, engine, transmission, differential_ratio, 
             tire_diameter, fuel, power_adder, notes, customer_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (vin, year, kwargs.get("make", "Dodge"), model, engine, transmission,
             kwargs.get("differential_ratio"), kwargs.get("tire_diameter"),
             kwargs.get("fuel"), kwargs.get("power_adder"), kwargs.get("notes"), customer_id),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_vehicles(self, customer_id: int = None) -> List[Dict]:
        if customer_id:
            rows = self.conn.execute(
                "SELECT * FROM vehicles WHERE customer_id = ? ORDER BY year DESC", (customer_id,)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM vehicles ORDER BY year DESC").fetchall()
        return [dict(r) for r in rows]

    def get_vehicle(self, vehicle_id: int) -> Optional[Dict]:
        row = self.conn.execute("SELECT * FROM vehicles WHERE vehicle_id = ?", (vehicle_id,)).fetchone()
        return dict(row) if row else None

    def search_vehicles(self, **kwargs) -> List[Dict]:
        """Search vehicles by attributes (engine, fuel, power_adder, etc.)."""
        conditions = []
        values = []
        for key, val in kwargs.items():
            if val and key in ("engine", "fuel", "power_adder", "model", "year", "make"):
                conditions.append(f"{key} LIKE ?")
                values.append(f"%{val}%")

        if not conditions:
            return self.get_vehicles()

        where = " AND ".join(conditions)
        rows = self.conn.execute(
            f"SELECT * FROM vehicles WHERE {where} ORDER BY year DESC", values
        ).fetchall()
        return [dict(r) for r in rows]

    # === Builds ===
    def add_build(self, vehicle_id: int, **kwargs) -> int:
        fields = ["vehicle_id"]
        values = [vehicle_id]
        for key in ["compression", "camshaft", "heads", "intake_manifold", "headers",
                     "exhaust", "supercharger", "pulley_upper", "pulley_lower",
                     "methanol", "nitrous", "fuel_pumps", "injectors",
                     "estimated_weight", "notes"]:
            if key in kwargs:
                fields.append(key)
                values.append(kwargs[key])

        placeholders = ", ".join(["?"] * len(values))
        field_names = ", ".join(fields)
        cur = self.conn.execute(f"INSERT INTO builds ({field_names}) VALUES ({placeholders})", values)
        self.conn.commit()
        return cur.lastrowid

    def get_builds(self, vehicle_id: int) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT * FROM builds WHERE vehicle_id = ? ORDER BY created_at DESC", (vehicle_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # === Revisions ===
    def add_revision(self, vehicle_id: int, revision_number: str,
                     build_id: int = None, notes: str = None,
                     what_changed: str = None, why_changed: str = None,
                     result: str = None, date: str = None, status: str = None) -> int:
        cur = self.conn.execute(
            """INSERT INTO revisions 
            (vehicle_id, build_id, revision_number, date, notes, what_changed, why_changed, result)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (vehicle_id, build_id, revision_number, date or datetime.now().isoformat(),
             notes, what_changed, why_changed, result),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_revisions(self, vehicle_id: int) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT * FROM revisions WHERE vehicle_id = ? ORDER BY revision_number", (vehicle_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def update_revision_status(self, revision_id: int, status: str):
        self.conn.execute(
            "UPDATE revisions SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE revision_id = ?",
            (status, revision_id),
        )
        self.conn.commit()

    # === Logs ===
    def add_log(self, vehicle_id: int, revision_id: int = None,
                filename: str = None, file_size: int = None,
                row_count: int = None, column_count: int = None,
                sample_rate: float = None, **kwargs) -> int:
        cur = self.conn.execute(
            """INSERT INTO logs 
            (revision_id, vehicle_id, filename, file_size, row_count, column_count,
             sample_rate, conditions, weather_temp, weather_pressure, weather_humidity, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (revision_id, vehicle_id, filename, file_size, row_count, column_count,
             sample_rate, kwargs.get("conditions"), kwargs.get("weather_temp"),
             kwargs.get("weather_pressure"), kwargs.get("weather_humidity"), kwargs.get("notes")),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_logs(self, vehicle_id: int = None, revision_id: int = None) -> List[Dict]:
        conditions = []
        values = []
        if vehicle_id:
            conditions.append("vehicle_id = ?")
            values.append(vehicle_id)
        if revision_id:
            conditions.append("revision_id = ?")
            values.append(revision_id)

        where = " AND ".join(conditions) if conditions else "1=1"
        rows = self.conn.execute(
            f"SELECT * FROM logs WHERE {where} ORDER BY created_at DESC", values
        ).fetchall()
        return [dict(r) for r in rows]

    # === Pulls ===
    def add_pull(self, log_id: int, **kwargs) -> int:
        fields = ["log_id"]
        values = [log_id]
        for key in ["pull_number", "gear", "start_rpm", "end_rpm", "duration_sec",
                     "peak_boost", "max_kr", "lambda_avg", "lambda_leanest",
                     "fuel_pressure_start", "fuel_pressure_min",
                     "injector_duty_peak", "is_wot"]:
            if key in kwargs:
                fields.append(key)
                values.append(kwargs[key])

        placeholders = ", ".join(["?"] * len(values))
        field_names = ", ".join(fields)
        cur = self.conn.execute(f"INSERT INTO pulls ({field_names}) VALUES ({placeholders})", values)
        self.conn.commit()
        return cur.lastrowid

    def get_pulls(self, log_id: int) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT * FROM pulls WHERE log_id = ? ORDER BY pull_number", (log_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # === Dyno ===
    def add_dyno_run(self, revision_id: int, whp: float, wtq: float,
                     boost: float = None, afr: float = None,
                     dyno_type: str = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO dyno_runs (revision_id, whp, wtq, boost, afr, dyno_type, date) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (revision_id, whp, wtq, boost, afr, dyno_type, datetime.now().isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    # === Channel Mappings ===
    def save_channel_mapping(self, original: str, hh_name: str):
        self.conn.execute(
            "INSERT OR IGNORE INTO channel_mappings (original_name, hh_name) VALUES (?, ?)",
            (original, hh_name),
        )
        self.conn.commit()

    def get_channel_mappings(self) -> Dict[str, str]:
        rows = self.conn.execute("SELECT original_name, hh_name FROM channel_mappings").fetchall()
        return {r["original_name"]: r["hh_name"] for r in rows}
