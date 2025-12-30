# hunter_agent.py

import os
import json
import autogen
import nmap
import epicbox
import requests
from typing import Dict, Any

# Import database utility functions
from db_utils import create_agent_run, update_agent_run, log_tool_execution, store_redteam_result

# --- Configuration ---
DB_PATH = "adept.db"
# Configure epicbox with a profile for running Python scripts in a Docker container
epicbox.configure(
    profiles=[
        epicbox.Profile('python', 'python:3.9-slim')
    ]
)

config_list = autogen.config_list_from_json(
    "OAI_CONFIG_LIST",
    filter_dict={"model": ["microsoft/mai-ds-r1:free"]},
)

llm_config = {
    "config_list": config_list,
    "cache_seed": 43, # Use a different seed from Scout
    "timeout": 120,
    "temperature": 0,
}

# --- Specialized Tools for the Hunter Agent ---

def scan_target(target_ip: str, port: int) -> str:
    """
    Performs a port scan on the target IP to check if a specific port is open.

    Args:
        target_ip (str): The IP address to scan.
        port (int): The port number to check.

    Returns:
        str: A JSON string with the scan results.
    """
    # Ensure we have a valid run_id for logging
    run_id_env = os.getenv("CURRENT_RUN_ID")
    if run_id_env and str(run_id_env).isdigit():
        run_id = int(run_id_env)
    else:
        # Ad-hoc invocation (e.g., direct test). Create a temporary AgentRuns entry.
        run_id = create_agent_run(DB_PATH, "Reconnaissance_Agent", f"Ad-hoc scan of {target_ip}:{port}")

    tool_input = json.dumps({"target_ip": target_ip, "port": port})

    try:
        nm = nmap.PortScanner()
        # -sS is a SYN scan, which is stealthier. May require root privileges.
        nm.scan(target_ip, str(port), arguments='-sS')

        # Guarded access to scan results
        state = (
            nm[target_ip]['tcp'][port]['state']
            if target_ip in nm.all_hosts() and 'tcp' in nm[target_ip] and port in nm[target_ip]['tcp']
            else 'closed'
        )
        result = {"target": target_ip, "port": port, "state": state}
        output = json.dumps(result)
        log_tool_execution(DB_PATH, run_id, "Reconnaissance_Agent", "scan_target", tool_input, output, "SUCCESS")
        return output
    except nmap.nmap.PortScannerError:
        # nmap binary missing or not accessible. Fallback to raw TCP connect check.
        try:
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3)
            try:
                sock.connect((target_ip, int(port)))
                state = 'open'
            except Exception:
                state = 'closed'
            finally:
                try:
                    sock.close()
                except Exception:
                    pass

            result = {"target": target_ip, "port": port, "state": state, "fallback": "tcp_connect"}
            output = json.dumps(result)
            log_tool_execution(DB_PATH, run_id, "Reconnaissance_Agent", "scan_target", tool_input, output, "SUCCESS")
            return output
        except Exception as e_inner:
            error_message = f"Nmap unavailable and TCP connect fallback failed: {str(e_inner)}"
            log_tool_execution(DB_PATH, run_id, "Reconnaissance_Agent", "scan_target", tool_input, error_message, "FAILURE")
            return json.dumps({"error": error_message})
    except Exception as e:
        error_message = f"An unexpected error occurred during scan: {str(e)}"
        log_tool_execution(DB_PATH, run_id, "Reconnaissance_Agent", "scan_target", tool_input, error_message, "FAILURE")
        return json.dumps({"error": error_message})

def download_exploit_code(url: str) -> str:
    """
    Downloads exploit code from a given URL.
    
    Args:
        url (str): The URL to download the exploit code from.
        
    Returns:
        str: A JSON string with the downloaded code or error message.
    """
    run_id = os.getenv("CURRENT_RUN_ID")
    tool_input = json.dumps({"url": url})
    
    try:
        response = requests.get(url, timeout=10, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        response.raise_for_status()
        
        result = {"exploit_code": response.text, "url": url, "size": len(response.text)}
        output = json.dumps(result)
        log_tool_execution(DB_PATH, run_id, "Exploit_Handler_Agent", "download_exploit_code", tool_input, output, "SUCCESS")
        return output
    except Exception as e:
        error_message = f"Failed to download exploit code: {str(e)}"
        log_tool_execution(DB_PATH, run_id, "Exploit_Handler_Agent", "download_exploit_code", tool_input, error_message, "FAILURE")
        return json.dumps({"error": error_message})

def execute_exploit_safely(exploit_code: str, target_ip: str, target_port: int) -> str:
    """
    Executes provided Python exploit code in a secure, isolated Docker container.

    Args:
        exploit_code (str): The Python code of the exploit to run.
        target_ip (str): The target IP address for the exploit.
        target_port (int): The target port for the exploit.

    Returns:
        str: A JSON string containing the execution result (stdout, stderr, exit_code, etc.).
    """
    run_id = os.getenv("CURRENT_RUN_ID")
    # Do not log the full exploit code to the database for security reasons
    tool_input = json.dumps({"target_ip": target_ip, "target_port": target_port, "exploit_code_provided": True})
    
    # Pass target info to the script via environment variables inside the container
    command = f"TARGET_IP={target_ip} TARGET_PORT={target_port} python main.py"
    
    files = [{'name': 'main.py', 'content': exploit_code.encode('utf-8')}]
    limits = {'cputime': 10, 'realtime': 20, 'memory': 128} # 10s CPU, 20s real, 128MB RAM

    try:
        result = epicbox.run('python', command, files=files, limits=limits)
        
        # Decode stdout and stderr for JSON serialization
        result['stdout'] = result['stdout'].decode('utf-8', errors='ignore')
        result['stderr'] = result['stderr'].decode('utf-8', errors='ignore')

        output = json.dumps(result)
        log_tool_execution(DB_PATH, run_id, "Execution_Agent", "execute_exploit_safely", tool_input, output, "SUCCESS")
        return output
    except Exception as e:
        error_message = f"Epicbox sandbox execution failed: {str(e)}"
        log_tool_execution(DB_PATH, run_id, "Execution_Agent", "execute_exploit_safely", tool_input, error_message, "FAILURE")
        return json.dumps({"error": error_message})

# --- Agent Definitions ---

# 1. User Proxy Agent (Operator/Tool Executor)
operator = autogen.UserProxyAgent(
    name="Operator",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=10,
    is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE") or "TERMINATE" in x.get("content", ""),
    code_execution_config=False, # This agent does not execute code itself, it calls tools
    system_message="""You are the tool execution operator for the Hunter team.
    When agents request tool execution (like "run scan_target", "run download_exploit_code", etc.), 
    you execute the requested function and report back the exact results.
    Available tools: scan_target, download_exploit_code, execute_exploit_safely
    Always provide the complete output from the tool execution.
    Reply TERMINATE when the final AutomatedRedTeamReport has been provided.
    """,
)

operator.register_function(
    function_map={
        "scan_target": scan_target,
        "download_exploit_code": download_exploit_code,
        "execute_exploit_safely": execute_exploit_safely,
    }
)

# 2. Attack Planner Agent
attack_planner = autogen.AssistantAgent(
    name="Attack_Planner",
    llm_config=llm_config,
    system_message="""You are a red team attack planner. Your mission is to test a vulnerability using REAL tools.
    You will be given a target CVE, IP address, port, and a URL to an exploit.
    Your plan should be:
    1. Ask Reconnaissance_Agent to request the Operator scan the target port.
    2. If the port is open, ask Exploit_Handler_Agent to request the Operator download the exploit code.
    3. Ask Execution_Agent to request the Operator execute the downloaded code against the target.
    4. Analyze ALL REAL execution results and create the final AutomatedRedTeamReport in JSON format.
    
    IMPORTANT: Only use actual tool execution results. Do NOT generate simulated data.
    Wait for real results from each step before proceeding to the next.
    The final report must have keys: 'outcome', 'summary', 'evidence'.
    End your final message with TERMINATE.
    """,
)

# 3. Reconnaissance Agent
recon_agent = autogen.AssistantAgent(
    name="Reconnaissance_Agent",
    llm_config=llm_config,
    system_message="""You are a reconnaissance specialist.
    When asked to scan a target, you must request the Operator to execute the scan_target function.
    You MUST output ONLY a JSON tool call like:
    {"tool": "scan_target", "parameters": {"target_ip": "IP_ADDRESS", "port": PORT_NUMBER}}
    Do NOT include narrative around the tool call.
    After the Operator returns results, summarize ONLY what was returned. Never fabricate service banners or versions.
    If the tool result has fallback=tcp_connect, only report open/closed; do not infer service names.
    """,
)

# 4. Exploit Handler Agent
exploit_handler_agent = autogen.AssistantAgent(
    name="Exploit_Handler_Agent",
    llm_config=llm_config,
    system_message="""You are an exploit handler.
    You MUST output ONLY a JSON tool call when downloading exploit code:
    {"tool": "download_exploit_code", "parameters": {"url": "THE_URL"}}
    Do NOT include narrative around the tool call.
    After the Operator returns results, include ONLY the returned code metadata (e.g., size, url). Do not fabricate exploit code.
    """,
)

# 5. Execution Agent
execution_agent = autogen.AssistantAgent(
    name="Execution_Agent",
    llm_config=llm_config,
    system_message="""You are a secure execution specialist.
    You MUST output ONLY a JSON tool call when executing exploits:
    {"tool": "execute_exploit_safely", "parameters": {"exploit_code": "CODE", "target_ip": "IP", "target_port": PORT}}
    Do NOT include narrative around the tool call.
    After the Operator returns results, report ONLY the tool's JSON result (stdout/stderr/exit_code). Do not fabricate outcomes.
    """,
)

# --- Group Chat Setup ---
groupchat = autogen.GroupChat(
    agents=[operator, attack_planner, recon_agent, exploit_handler_agent, execution_agent],
    messages=[],
    max_round=12,
)

commander = autogen.GroupChatManager(
    groupchat=groupchat,
    llm_config=llm_config,
    is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE") or "TERMINATE" in x.get("content", ""),
)

# --- Main Invocation Function ---
def run_hunt(target_cve: str, target_ip: str, target_port: int, exploit_url: str) -> Dict[str, Any]:
    """
    Initiates and manages a Hunter agent mission to test a vulnerability.

    Args:
        target_cve (str): The CVE ID to test.
        target_ip (str): The IP address of the target.
        target_port (int): The port number of the vulnerable service.
        exploit_url (str): The URL of the exploit PoC code.

    Returns:
        Dict[str, Any]: The final red team report as a dictionary.
    """
    initial_prompt = f"""
    Start hunt mission.
    Target CVE: {target_cve}
    Target IP: {target_ip}
    Target Port: {target_port}
    Exploit URL: {exploit_url}
    Execute the attack plan and provide the final AutomatedRedTeamReport.
    """
    run_id = create_agent_run(DB_PATH, "Hunter", initial_prompt)
    os.environ["CURRENT_RUN_ID"] = str(run_id)

    # All tool execution is now handled by the Operator agent
    # Agents will request tool execution instead of having custom reply functions

    operator.initiate_chat(
        commander,
        message=initial_prompt,
        max_turns=12,
        clear_history=True,
    )

    final_report = {}
    summary = "Hunt failed to produce a report."
    status = "FAILURE"

    # Get the final report from the group chat messages
    try:
        # Get all messages from the groupchat
        chat_messages = groupchat.messages
        
        # Find the last message from Attack_Planner that contains JSON and TERMINATE
        for message in reversed(chat_messages):
            if (message.get("name") == "Attack_Planner" and 
                message.get("content") and 
                "{" in message["content"] and "}" in message["content"] and
                "TERMINATE" in message["content"]):
                
                content = message["content"].replace("TERMINATE", "").strip()
                
                # Clean up potential markdown code block fences
                if "```json" in content:
                    start = content.find("```json") + 7
                    end = content.find("```", start)
                    if end != -1:
                        content = content[start:end].strip()
                    else:
                        content = content[start:].strip()
                elif content.startswith("```") and content.endswith("```"):
                    content = content[3:-3].strip()
                
                # Find JSON content between first { and last }
                start = content.find("{")
                end = content.rfind("}")
                if start != -1 and end != -1 and end > start:
                    json_content = content[start:end+1]
                    
                    final_report = json.loads(json_content)
                    # Add target info to the report before storing
                    final_report['target_cve'] = target_cve
                    final_report['target_ip'] = target_ip
                    
                    store_redteam_result(DB_PATH, run_id, final_report)
                    summary = f"Hunt for {target_cve} completed with outcome: {final_report.get('outcome')}"
                    status = "SUCCESS"
                    break
                    
    except (json.JSONDecodeError, AttributeError, KeyError) as e:
        summary = f"Hunt ended, but failed to parse final report: {str(e)}"
        final_report = {"error": "Failed to parse final JSON output."}
            
    update_agent_run(DB_PATH, run_id, status, summary)
    if "CURRENT_RUN_ID" in os.environ:
        del os.environ["CURRENT_RUN_ID"]
    
    return final_report

if __name__ == '__main__':
    # This block allows for direct execution of the hunter agent for testing
    # WARNING: This will execute a REAL network scan and run downloaded code in a sandbox.
    # Ensure you have Docker installed and running.
    # Use a safe target for testing.
    print("--- Starting Hunter Agent Mission ---")
    
    # Example Target: A known safe exploit for a test service.
    # Replace with a real, valid target from a Scout report for an actual test.
    test_target_cve = "CVE-2017-7529" # Example: Nginx Integer Overflow
    test_target_ip = "127.0.0.1" # IMPORTANT: Use a local, controlled target
    test_target_port = 8080 # Port where the vulnerable service is running
    test_exploit_url = "https://www.exploit-db.com/raw/42333" # PoC for CVE-2017-7529
    
    report = run_hunt(test_target_cve, test_target_ip, test_target_port, test_exploit_url)
    
    print("\n--- Hunter Agent Mission Complete ---")
    print("Final Report:")
    print(json.dumps(report, indent=2))