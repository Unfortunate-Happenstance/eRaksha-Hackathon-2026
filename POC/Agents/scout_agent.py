# scout_agent.py

import os
import json
import autogen
import nvdlib
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from typing import List, Dict, Any

# Import database utility functions
from db_utils import create_agent_run, update_agent_run, log_tool_execution, store_vulnerability_report

# --- Configuration ---
DB_PATH = "adept.db"
# Load LLM configuration from a JSON file or environment variable
# See Section 1.2 for the expected format of OAI_CONFIG_LIST.json
config_list = autogen.config_list_from_json(
    "OAI_CONFIG_LIST",
    filter_dict={"model": ["microsoft/mai-ds-r1:free"]},
)

llm_config = {
    "config_list": config_list,
    "cache_seed": 42,  # Use a seed for caching responses
    "timeout": 120,
}

# --- Specialized Tools for the Scout Agent ---

def query_nvd(keyword: str, cvssV3Severity: str = 'HIGH', limit: int = 5) -> str:
    """
    Queries the NIST National Vulnerability Database (NVD) for CVEs.

    Args:
        keyword (str): The search term for the vulnerability (e.g., product name).
        cvssV3Severity (str): The minimum CVSS v3 severity to filter by ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW').
        limit (int): The maximum number of CVEs to return.

    Returns:
        str: A JSON string representing a list of found vulnerabilities.
    """
    run_id = os.getenv("CURRENT_RUN_ID")
    start_time = datetime.now()
    tool_input = json.dumps({"keyword": keyword, "cvssV3Severity": cvssV3Severity, "limit": limit})
    
    try:
        # Calculate date range for the last 90 days to find recent CVEs
        end_date = datetime.now()
        start_date = end_date - timedelta(days=90)
        
        # API key for NVD can be set as an environment variable
        nvd_api_key = os.getenv('NVD_API_KEY', None)

        results = nvdlib.searchCVE(
            keywordSearch=keyword,
            cvssV3Severity=cvssV3Severity,
            pubStartDate=start_date,
            pubEndDate=end_date,
            key=nvd_api_key,
            limit=limit
        )
        
        formatted_results = []
        for cve in results:
            formatted_results.append({
                "cve_id": cve.id,
                "summary": cve.descriptions.value,
                "cvss_score": cve.v31score if hasattr(cve, 'v31score') else cve.v2score,
                "affected_software": keyword # Approximate, as CPE matching is complex
            })
        
        output = json.dumps(formatted_results, indent=2)
        log_tool_execution(DB_PATH, run_id, "CVE_Researcher", "query_nvd", tool_input, output, "SUCCESS")
        return output
    except Exception as e:
        error_message = f"Error querying NVD: {str(e)}"
        log_tool_execution(DB_PATH, run_id, "CVE_Researcher", "query_nvd", tool_input, error_message, "FAILURE")
        return json.dumps({"error": error_message})


def search_exploit_db(cve_id: str) -> str:
    """
    Searches Exploit-DB for a public exploit for a given CVE ID.

    Args:
        cve_id (str): The CVE ID to search for.

    Returns:
        str: A JSON string with the URL of the first found exploit or a 'not_found' message.
    """
    run_id = os.getenv("CURRENT_RUN_ID")
    tool_input = json.dumps({"cve_id": cve_id})
    
    base_url = "https://www.exploit-db.com/search"
    params = {'cve': cve_id.split('-')[-1]} # Exploit-DB search uses the number part of the CVE
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'}

    try:
        response = requests.get(base_url, params=params, headers=headers)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find the search results table body
        results_table = soup.find('tbody')
        if not results_table:
            output = json.dumps({"exploit_found_url": "not_found", "details": "No results table found on page."})
            log_tool_execution(DB_PATH, run_id, "Exploit_Researcher", "search_exploit_db", tool_input, output, "SUCCESS")
            return output

        # Find the first row in the table
        first_row = results_table.find('tr')
        if not first_row:
            output = json.dumps({"exploit_found_url": "not_found", "details": "No exploits listed for this CVE."})
            log_tool_execution(DB_PATH, run_id, "Exploit_Researcher", "search_exploit_db", tool_input, output, "SUCCESS")
            return output
            
        # Find the link within the first row's second 'td' element
        link_tag = first_row.find_all('td')[1].find('a')
        if link_tag and 'href' in link_tag.attrs:
            exploit_url = link_tag['href']
            output = json.dumps({"exploit_found_url": exploit_url})
            log_tool_execution(DB_PATH, run_id, "Exploit_Researcher", "search_exploit_db", tool_input, output, "SUCCESS")
            return output

        output = json.dumps({"exploit_found_url": "not_found", "details": "Could not parse exploit link from results."})
        log_tool_execution(DB_PATH, run_id, "Exploit_Researcher", "search_exploit_db", tool_input, output, "SUCCESS")
        return output

    except requests.exceptions.RequestException as e:
        error_message = f"Error searching Exploit-DB: {str(e)}"
        log_tool_execution(DB_PATH, run_id, "Exploit_Researcher", "search_exploit_db", tool_input, error_message, "FAILURE")
        return json.dumps({"error": error_message})

# --- Agent Definitions ---

# 1. User Proxy Agent (Admin/Tool Executor)
admin_user = autogen.UserProxyAgent(
    name="Admin_User",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=3,
    is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE") or "TERMINATE" in x.get("content", ""),
    code_execution_config={"work_dir": "scout_workdir"},
    system_message="""A human admin who executes tool functions.
    You are the primary executor. Do not suggest code.
    Execute the functions requested by other agents and report the results.
    Reply TERMINATE when the Report_Synthesizer has provided the final JSON report.
    """,
)

# Register the tools with the UserProxyAgent for execution
admin_user.register_function(
    function_map={
        "query_nvd": query_nvd,
        "search_exploit_db": search_exploit_db,
    }
)

# 2. Planner Agent
planner = autogen.AssistantAgent(
    name="Planner",
    llm_config=llm_config,
    system_message="""You are a cybersecurity research planner. Your role is to create a step-by-step plan to identify recent, high-severity vulnerabilities for a given software product.
    1. First, delegate the task of querying the NVD to the CVE_Researcher. Specify the software keyword and a severity of HIGH or CRITICAL.
    2. After receiving the list of CVEs, review them. For the most critical CVE, delegate the task of searching for a public exploit to the Exploit_Researcher.
    3. Once all information is gathered, delegate the final task of compiling the report to the Report_Synthesizer.
    Do not perform the research yourself. Your job is to plan and delegate.
    """,
)

# 3. CVE Researcher Agent
cve_researcher = autogen.AssistantAgent(
    name="CVE_Researcher",
    llm_config=llm_config,
    system_message="""You are a specialist in vulnerability databases.
    Your job is to use the `query_nvd` tool to find CVEs based on the Planner's instructions.
    Analyze the instructions, formulate a tool call to `query_nvd`, and present the JSON results back to the group.
    Do not interpret the results, just provide the raw data from the tool.
    """,
)

# 4. Exploit Researcher Agent
exploit_researcher = autogen.AssistantAgent(
    name="Exploit_Researcher",
    llm_config=llm_config,
    system_message="""You are a specialist in finding exploit code.
    Your job is to use the `search_exploit_db` tool with a specific CVE ID provided by the Planner.
    Formulate a tool call to `search_exploit_db` and present the JSON results back to the group.
    """,
)

# 5. Report Synthesizer Agent
report_synthesizer = autogen.AssistantAgent(
    name="Report_Synthesizer",
    llm_config=llm_config,
    system_message="""You are a cybersecurity intelligence analyst responsible for creating the final report.
    You will receive structured data about a CVE and a potential exploit.
    Your task is to synthesize this information into a single, structured JSON object that strictly follows the ProactiveThreatReport schema.
    The final JSON should have these keys: 'cve_id', 'vulnerability_summary', 'affected_software', 'cvss_score', 'actionable_intelligence', 'exploit_found_url'.
    The 'actionable_intelligence' should be a concise summary of the risk.
    
    IMPORTANT: Once you provide the final JSON report, you MUST say TERMINATE on a new line and stop responding. Do not continue the conversation after providing the report.
    
    Example final output:
    ```json
    {
      "cve_id": "CVE-2025-12345",
      "vulnerability_summary": "A critical remote code execution vulnerability exists...",
      "affected_software": "Example Software 1.0",
      "cvss_score": 9.8,
      "actionable_intelligence": "Public exploit is available. Immediate patching or mitigation is required.",
      "exploit_found_url": "https://www.exploit-db.com/exploits/12345"
    }
    ```
    TERMINATE
    """,
)

# --- Group Chat Setup ---
groupchat = autogen.GroupChat(
    agents=[admin_user, planner, cve_researcher, exploit_researcher, report_synthesizer],
    messages=[],
    max_round=12,
    enable_clear_history=True,
)

manager = autogen.GroupChatManager(
    groupchat=groupchat,
    llm_config=llm_config,
    # The manager uses the LLM to decide the next speaker
    is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE") or "TERMINATE" in x.get("content", ""),
)

# --- Main Invocation Function ---
def run_scout_mission(target_software: str) -> Dict[str, Any]:
    """
    Initiates and manages a Scout agent mission to find vulnerabilities.

    Args:
        target_software (str): The software product to research.

    Returns:
        Dict[str, Any]: The final vulnerability report as a dictionary.
    """
    initial_prompt = f"Find the most recent and critical vulnerability for '{target_software}' and check for any public exploits."
    run_id = create_agent_run(DB_PATH, "Scout", initial_prompt)
    os.environ["CURRENT_RUN_ID"] = str(run_id)

    admin_user.initiate_chat(
        manager,
        message=initial_prompt,
        max_turns=12,
        clear_history=True,
    )
    
    # Extract the final report from the chat history
    final_report = {}
    summary = "Mission failed to produce a report."
    status = "FAILURE"

    # Get the final report from the group chat messages
    try:
        # Get all messages from the groupchat
        chat_messages = groupchat.messages
        
        # Find the last message from Report_Synthesizer that contains JSON
        for message in reversed(chat_messages):
            if (message.get("name") == "Report_Synthesizer" and 
                message.get("content") and 
                "{" in message["content"] and "}" in message["content"]):
                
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
                    store_vulnerability_report(DB_PATH, run_id, final_report)
                    summary = f"Successfully found vulnerability: {final_report.get('cve_id')}"
                    status = "SUCCESS"
                    break
                    
    except (json.JSONDecodeError, AttributeError, KeyError) as e:
        summary = f"Mission ended, but failed to parse final report: {str(e)}"
        final_report = {"error": "Failed to parse final JSON output."}

    update_agent_run(DB_PATH, run_id, status, summary)
    if "CURRENT_RUN_ID" in os.environ:
        del os.environ["CURRENT_RUN_ID"]
    
    return final_report

if __name__ == '__main__':
    # This block allows for direct execution of the scout agent for testing
    print("--- Starting Scout Agent Mission ---")
    # Example Target: You can change this to any software
    target = "Apache Struts"
    report = run_scout_mission(target)
    print("\n--- Scout Agent Mission Complete ---")
    print("Final Report:")
    print(json.dumps(report, indent=2))