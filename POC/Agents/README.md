# A.D.E.P.T. Agents for Home IoT Security

This document provides the technical details for the `scout_agent.py`, `hunter_agent.py`, and `db_utils.py` modules adapted for home IoT security. These modules are part of Project A.D.E.P.T. 2.0 (Agentic, Decentralized, and Explainable Proactive Threat-defense) and are designed for autonomous IoT cybersecurity operations in consumer environments. They are built using the Microsoft AutoGen framework and are engineered for programmatic invocation and detailed auditing.

## 1. Core Infrastructure & Data Schema

A shared SQLite database, `adept.db`, serves as the persistence and auditing layer for all agent operations in the home IoT context. All database interactions are handled by the `db_utils.py` module to ensure consistency and separation of concerns. This design allows for detailed auditing and programmatic access to agent data for security management.

### 1.1. Database Schema (`adept.db`)

The database is structured to provide complete traceability for every agent mission in the home network, from device discovery to threat response, including a granular log of every tool used.

| Table Name | Column Name | Data Type | Description |
| :--- | :--- | :--- | :--- |
| **`AgentRuns`** | `run_id` | INTEGER | **Primary Key.** Unique ID for each agent system execution. |
| | `agent_name` | TEXT | Name of the primary agent ('Scout', 'Hunter', 'Sentinel', etc.). |
| | `start_time` | TEXT | ISO 8601 timestamp of when the run was initiated. |
| | `end_time` | TEXT | ISO 8601 timestamp of when the run concluded. |
| | `status` | TEXT | Final status ('SUCCESS', 'FAILURE', 'IN\_PROGRESS'). |
| | `initial_prompt` | TEXT | The initial task given to the agent system. |
| | `final_summary` | TEXT | A human-readable summary of the run's outcome. |
| **`DeviceInventory`** | `device_id` | INTEGER | **Primary Key.** Unique ID for each discovered IoT device. |
| | `run_id` | INTEGER | **Foreign Key** linking to `AgentRuns.run_id`. |
| | `device_name` | TEXT | Name or type of the device (e.g., 'Smart TV', 'Camera'). |
| | `ip_address` | TEXT | IP address of the device. |
| | `mac_address` | TEXT | MAC address for identification. |
| | `risk_score` | REAL | Calculated risk score based on profiling. |
| | `firmware_version` | TEXT | Detected firmware version. |
| **`VulnerabilitiesDiscovered`** | `report_id` | INTEGER | **Primary Key.** Unique ID for each vulnerability report. |
| | `device_id` | INTEGER | **Foreign Key** linking to `DeviceInventory.device_id`. |
| | `cve_id` | TEXT | The CVE identifier (e.g., 'CVE-2025-12345'). |
| | `summary` | TEXT | The official summary of the vulnerability. |
| | `cvss_score` | REAL | The CVSS v3.1 base score. |
| | `actionable_intelligence` | TEXT | Summary of the risk and recommended action for home user. |
| **`DeceptionEvents`** | `event_id` | INTEGER | **Primary Key.** Unique ID for each deception event. |
| | `run_id` | INTEGER | **Foreign Key** linking to `AgentRuns.run_id`. |
| | `honeypot_type` | TEXT | Type of honeypot (e.g., 'SSH', 'RTSP'). |
| | `attacker_ip` | TEXT | IP of the entity interacting with honeypot. |
| | `outcome` | TEXT | Result ('Detected', 'Engaged', 'Blocked'). |
| | `evidence` | TEXT | Captured interaction logs. |
| **`ToolExecutionLogs`** | `log_id` | INTEGER | **Primary Key.** Unique ID for each tool execution event. |
| | `run_id` | INTEGER | **Foreign Key** linking to `AgentRuns.run_id`. |
| | `timestamp` | TEXT | ISO 8601 timestamp of when the tool was called. |
| | `agent_name` | TEXT | The name of the sub-agent that invoked the tool. |
| | `tool_name` | TEXT | The name of the function that was executed. |
| | `tool_input` | TEXT | A JSON string of the arguments passed to the tool. |
| | `tool_output` | TEXT | The captured output from the tool. |
| | `status` | TEXT | The execution status of the tool call ('SUCCESS', 'FAILURE'). |

### 1.2. Configuration

Agent LLM configuration is managed via an `OAI_CONFIG_LIST.json` file in the project root. The system is pre-configured to use lightweight models suitable for edge deployment in home environments. [2, 3]

**`OAI_CONFIG_LIST.json` Example:**

```json

```

You must replace `"YOUR_OPENROUTER_API_KEY"` with your key from [openrouter.ai](https://openrouter.ai).

-----

## 2\. Scout Agent (`scout_agent.py`)

The Scout Agent is an autonomous OSINT (Open-Source Intelligence) and vulnerability researcher. It proactively scans for new threats related to specified software. [1]

### 2.1. Architecture

The Scout employs a "Deep Agent" architecture using an AutoGen `GroupChat` to emulate a human research team. [4, 1] This creates "context quarantine," where specialized sub-agents focus on specific tasks, improving reliability. [4, 5, 1]

  * **`Planner`**: Decomposes the research task into a logical plan.
  * **`CVE_Researcher`**: Specialist for querying the National Vulnerability Database.
  * **`Exploit_Researcher`**: Specialist for finding public proof-of-concept exploits.
  * **`Report_Synthesizer`**: Compiles the final intelligence report.
  * **`Admin_User`**: A `UserProxyAgent` that executes all tool calls on behalf of the team. [6, 7]

### 2.2. Tools

  * **`query_nvd`**: Interfaces with the NIST NVD using the `nvdlib` library to find CVEs based on keywords and severity. [8, 9]
  * **`search_exploit_db`**: Scrapes the Exploit-DB website using `requests` and `BeautifulSoup` to find URLs for public exploits associated with a CVE. [10, 11]

### 2.3. How to Interface

The agent is invoked via the `run_scout_mission` function.

**Function Signature:**

```python
def run_scout_mission(target_software: str) -> Dict[str, Any]:
```

**Example Usage:**

```python
from scout_agent import run_scout_mission

# Initiate a mission to find vulnerabilities in Apache Struts
report = run_scout_mission("Apache Struts")

print(report)
```

**Returned JSON Structure:**

```json
{
  "cve_id": "CVE-2025-12345",
  "vulnerability_summary": "A critical remote code execution vulnerability exists...",
  "affected_software": "Apache Struts 2.5.x",
  "cvss_score": 9.8,
  "actionable_intelligence": "Public exploit is available. Immediate patching is required.",
  "exploit_found_url": "https://www.exploit-db.com/exploits/12345"
}
```

-----

## 3\. Hunter Agent (`hunter_agent.py`)

The Hunter Agent is an autonomous red team operator. It takes intelligence from the Scout and executes a controlled, simulated attack to validate defensive measures. [1]

### 3.1. Architecture

The Hunter is architected as a security-first "Deep Agent" group chat that models a cyber kill chain. This enforces a strict separation of duties, where the agent handling exploit code (`Exploit_Handler_Agent`) cannot execute it, and only the `Execution_Agent` can interact with the secure sandbox. [1]

  * **`Attack_Planner`**: Creates a high-level plan for the simulated attack.
  * **`Reconnaissance_Agent`**: Scans the target to verify the attack vector.
  * **`Exploit_Handler_Agent`**: Downloads the exploit code but cannot run it.
  * **`Execution_Agent`**: The *only* agent authorized to run code within the secure sandbox.
  * **`Operator`**: A `UserProxyAgent` that executes all tool calls. [6, 7]

### 3.2. Tools

  * **`scan_target`**: Uses the `python-nmap` library to perform network reconnaissance and confirm if a target port is open. [12, 13]
  * **`execute_exploit_safely`**: The core security tool. It uses the `epicbox` library to execute arbitrary exploit code in a temporary, isolated Docker container, capturing all output safely without risk to the host system. [14, 1]

### 3.3. How to Interface

The agent is invoked via the `run_hunt` function.

**Function Signature:**

```python
def run_hunt(target_cve: str, target_ip: str, target_port: int, exploit_url: str) -> Dict[str, Any]:
```

**Example Usage:**

```python
from hunter_agent import run_hunt

# Initiate a mission to test a vulnerability
# WARNING: This executes a real network scan and runs code in a Docker sandbox.
# Ensure Docker is running and the target is safe and authorized for testing.
report = run_hunt(
    target_cve="CVE-2017-7529",
    target_ip="127.0.0.1",
    target_port=8080,
    exploit_url="https://www.exploit-db.com/raw/42333"
)

print(report)
```

**Returned JSON Structure:**

```json
{
  "outcome": "BLOCKED",
  "summary": "The simulated RCE attack targeting CVE-2017-7529 was successfully neutralized.",
  "evidence_log": "...",
  "target_cve": "CVE-2017-7529",
  "target_ip": "127.0.0.1"
}
```

-----

## 4\. Core Utilities (`db_utils.py`)

This module abstracts all direct database interactions, providing a consistent and safe API for the agent modules to persist data. It handles connection management, query execution, and data formatting.

### 4.1. Functions

  * **`initialize_database(db_path)`**

      * **Description**: Creates the SQLite database file and all required tables if they do not already exist. This function is safe to call at the start of any process.

  * **`create_agent_run(db_path, agent_name, initial_prompt)`**

      * **Description**: Inserts a new record into the `AgentRuns` table to mark the beginning of a mission. It sets the status to `IN_PROGRESS` and returns the unique `run_id` for the new mission.

  * **`update_agent_run(db_path, run_id, status, final_summary)`**

      * **Description**: Updates the record for a given `run_id` in the `AgentRuns` table with its final status (`SUCCESS` or `FAILURE`), a summary of the outcome, and the mission's end time.

  * **`log_tool_execution(db_path, run_id, agent_name, tool_name, tool_input, tool_output, status)`**

      * **Description**: Creates a detailed audit log for a single tool call by inserting a record into the `ToolExecutionLogs` table. This is critical for traceability.

  * **`store_vulnerability_report(db_path, run_id, report_data)`**

      * **Description**: Takes the final dictionary report from a Scout mission and inserts its contents into the `VulnerabilitiesDiscovered` table, linking it to the parent `run_id`.

  * **`store_redteam_result(db_path, run_id, result_data)`**

      * **Description**: Takes the final dictionary report from a Hunter mission and inserts its contents into the `RedTeamResults` table, linking it to the parent `run_id`.