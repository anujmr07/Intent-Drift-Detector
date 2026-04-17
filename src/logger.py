import json
import os
from datetime import datetime

class SessionLogger:
    def __init__(self, log_dir="logs", filename="session_history.json"):
        self.log_dir = log_dir
        self.filename = filename
        self.filepath = os.path.join(self.log_dir, self.filename)
        
        # Create directory if it doesn't exist
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
            
        # Initialize empty log file if it doesn't exist
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w') as f:
                json.dump([], f)

    def log_drift(self, from_intent: str, to_intent: str, trigger_message: str):
        """Log a confirmed intent drift event."""
        # Read existing
        with open(self.filepath, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
                
        # Append new event
        drift_event = {
            "timestamp": datetime.now().isoformat(),
            "from_intent": from_intent,
            "to_intent": to_intent,
            "trigger_message": trigger_message
        }
        data.append(drift_event)
        
        # Write back
        with open(self.filepath, 'w') as f:
            json.dump(data, f, indent=4)
