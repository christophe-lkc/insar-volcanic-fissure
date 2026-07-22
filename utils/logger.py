import sys
import os
from datetime import datetime
import atexit

class Logger:
    def __init__(self, logs_dir="logs", comment=None):
        # Create the logs directory if it doesn't exist
        os.makedirs(logs_dir, exist_ok=True)
        
        # Get the name of the script being executed
        script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
        
        # Current date and time
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        # Build the full log filename with optional comment
        if comment:
            log_filename = os.path.join(logs_dir, f"Log_{script_name}_{timestamp}_{comment}.txt")
        else:
            log_filename = os.path.join(logs_dir, f"Log_{script_name}_{timestamp}.txt")
        
        # Keep reference to the original stdout
        self.terminal = sys.stdout
        self.log = open(log_filename, "w", encoding="utf-8")
        
        # Automatically close the log file at program exit
        atexit.register(self.close)
        print(f"[Logger] Output redirected to: {log_filename}\n")
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    
    def flush(self):
        # Needed for compatibility with print(..., flush=True)
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        try:
            self.log.close()
        except Exception:
            pass

def init_logger(logs_dir="logs", comment=None):
    """
    Initialize the global logger.
    
    Args:
        logs_dir: Directory to save log files (default: "logs")
        comment: Optional comment to add to log filename
    
    Call this function at the very beginning of your main script.
    """
    sys.stdout = Logger(logs_dir, comment=comment)
    sys.stderr = sys.stdout  # capture errors too
    