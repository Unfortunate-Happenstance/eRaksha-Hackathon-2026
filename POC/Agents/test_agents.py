import json
from scout_agent import run_scout_mission
from hunter_agent import run_hunt
from db_utils import initialize_database

def main():
    """
    Main orchestration script for the A.D.E.P.T. proactive loop.
    """
    print("Initializing A.D.E.P.T. database...")
    initialize_database("adept.db")
    
    # --- FIND PHASE ---
    target_software = "Apache Struts" # This could be a parameter from the dashboard
    print(f"\n Starting Scout mission for: {target_software}")
    
    scout_report = run_scout_mission(target_software)
    
    if "error" in scout_report or not scout_report.get("cve_id"):
        print(" Scout mission concluded without a viable vulnerability. Halting.")
        return

    print(f" Scout mission successful. Found vulnerability: {scout_report['cve_id']}")
    print(json.dumps(scout_report, indent=2))

    # --- HARDEN PHASE (Placeholder) ---
    # In a real system, this is where the Strategist agent would be called
    # to apply a virtual patch or other mitigation.
    print("\n Harden phase (simulation). Applying virtual patch...")
    is_hardened = True # Assume hardening is successful for this simulation

    if not is_hardened:
        print(" Hardening failed. Halting test phase.")
        return

    # --- TEST PHASE ---
    if scout_report.get("exploit_found_url") and scout_report["exploit_found_url"]!= "not_found":
        print(f"\n Starting Hunter mission to test hardening for {scout_report['cve_id']}")
        
        # In a real deployment, these would be the actual IP and port of the hardened asset
        target_ip = "127.0.0.1" 
        target_port = 8080 
        
        hunt_result = run_hunt(
            target_cve=scout_report['cve_id'],
            target_ip=target_ip,
            target_port=target_port,
            exploit_url=scout_report['exploit_found_url']
        )
        
        print(f" Hunter mission complete. Outcome: {hunt_result.get('outcome')}")
        print(json.dumps(hunt_result, indent=2))
    else:
        print("\n No public exploit found by Scout. Skipping Hunter mission.")

if __name__ == "__main__":
    main()