# db_utils.py

import sqlite3
import json
from datetime import datetime

DB_PATH = "adept.db"

def initialize_database(db_path: str = DB_PATH):
    """
    Initializes the database and creates the necessary tables if they don't exist.
    This function is idempotent and safe to run on every application start.
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        # AgentRuns Table: Master log for every agent invocation.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS AgentRuns (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_name TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT,
            status TEXT NOT NULL,
            initial_prompt TEXT NOT NULL,
            final_summary TEXT
        )
        """)

        # VulnerabilitiesDiscovered Table: Stores structured findings from the Scout Agent.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS VulnerabilitiesDiscovered (
            report_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            cve_id TEXT NOT NULL,
            summary TEXT NOT NULL,
            affected_software TEXT,
            cvss_score REAL,
            actionable_intelligence TEXT,
            exploit_found_url TEXT,
            FOREIGN KEY(run_id) REFERENCES AgentRuns(run_id)
        )
        """)

        # RedTeamResults Table: Stores structured outcomes from the Hunter Agent.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS RedTeamResults (
            test_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            target_cve TEXT NOT NULL,
            target_ip TEXT NOT NULL,
            outcome TEXT NOT NULL,
            summary TEXT NOT NULL,
            evidence_log TEXT,
            FOREIGN KEY(run_id) REFERENCES AgentRuns(run_id)
        )
        """)

        # ToolExecutionLogs Table: Granular, immutable log of every tool call.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS ToolExecutionLogs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            agent_name TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            tool_input TEXT,
            tool_output TEXT,
            status TEXT NOT NULL,
            FOREIGN KEY(run_id) REFERENCES AgentRuns(run_id)
        )
        """)
        conn.commit()

def create_agent_run(db_path: str, agent_name: str, initial_prompt: str) -> int:
    """
    Logs the start of a new agent run and returns the unique run_id.
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        start_time = datetime.utcnow().isoformat()
        cursor.execute(
            "INSERT INTO AgentRuns (agent_name, start_time, status, initial_prompt) VALUES (?,?,?,?)",
            (agent_name, start_time, "IN_PROGRESS", initial_prompt)
        )
        conn.commit()
        return cursor.lastrowid

def update_agent_run(db_path: str, run_id: int, status: str, final_summary: str):
    """
    Updates an agent run record with its final status, summary, and end time.
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        end_time = datetime.utcnow().isoformat()
        cursor.execute(
            "UPDATE AgentRuns SET end_time =?, status =?, final_summary =? WHERE run_id =?",
            (end_time, status, final_summary, run_id)
        )
        conn.commit()

def log_tool_execution(db_path: str, run_id: int, agent_name: str, tool_name: str, tool_input: str, tool_output: str, status: str):
    """
    Logs a single tool execution event to the database for auditing.
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        timestamp = datetime.utcnow().isoformat()
        cursor.execute(
            """
            INSERT INTO ToolExecutionLogs 
            (run_id, timestamp, agent_name, tool_name, tool_input, tool_output, status) 
            VALUES (?,?,?,?,?,?,?)
            """,
            (run_id, timestamp, agent_name, tool_name, tool_input, tool_output, status)
        )
        conn.commit()

def store_vulnerability_report(db_path: str, run_id: int, report_data: dict):
    """
    Stores the final JSON report from a Scout mission into the database.
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO VulnerabilitiesDiscovered 
            (run_id, cve_id, summary, affected_software, cvss_score, actionable_intelligence, exploit_found_url) 
            VALUES (?,?,?,?,?,?,?)
            """,
            (
                run_id,
                report_data.get('cve_id'),
                report_data.get('vulnerability_summary'), # Note the key name difference
                report_data.get('affected_software'),
                report_data.get('cvss_score'),
                report_data.get('actionable_intelligence'),
                report_data.get('exploit_found_url')
            )
        )
        conn.commit()

def store_redteam_result(db_path: str, run_id: int, result_data: dict):
    """
    Stores the final JSON report from a Hunter mission into the database.
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO RedTeamResults 
            (run_id, target_cve, target_ip, outcome, summary, evidence_log) 
            VALUES (?,?,?,?,?,?)
            """,
            (
                run_id,
                result_data.get('target_cve'),
                result_data.get('target_ip'),
                result_data.get('outcome'),
                result_data.get('summary'),
                json.dumps(result_data.get('evidence')) # Store evidence as a JSON string
            )
        )
        conn.commit()