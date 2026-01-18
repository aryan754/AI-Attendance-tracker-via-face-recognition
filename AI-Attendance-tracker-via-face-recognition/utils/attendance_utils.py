"""
Attendance Management Utility Functions
Handles CSV operations and attendance logic
"""

import pandas as pd
import os
from datetime import datetime

# Directory paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
ATTENDANCE_FILE = os.path.join(DATA_DIR, 'attendance.csv')

def ensure_attendance_file():
    """Create attendance CSV with headers if it doesn't exist"""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=['Roll Number', 'Name', 'Date', 'Time', 'Status'])
        df.to_csv(ATTENDANCE_FILE, index=False)

def check_already_marked(roll_no, date=None):
    """
    Check if attendance already marked for student on given date
    
    Args:
        roll_no: student roll number
        date: date string (DD-MM-YYYY), defaults to today
    
    Returns:
        boolean: True if already marked, False otherwise
    """
    ensure_attendance_file()
    
    if date is None:
        date = datetime.now().strftime('%Y-%m-%d')
    
    try:
        df = pd.read_csv(ATTENDANCE_FILE)
        
        # Check if record exists for this roll number and date
        existing = df[(df['Roll Number'] == roll_no) & (df['Date'] == date)]
        
        return len(existing) > 0
    except Exception as e:
        print(f"Error checking attendance: {e}")
        return False

def mark_attendance(roll_no, name):
    """
    Mark attendance for a student
    
    Args:
        roll_no: student roll number
        name: student name
    
    Returns:
        (success, message)
    """
    ensure_attendance_file()
    
    # Get current date and time
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    # Check if already marked today
    if check_already_marked(roll_no, date_str):
        return False, f"Attendance already marked for {name} today!"
    
    try:
        # Create new attendance record
        new_record = {
            'Roll Number': roll_no,
            'Name': name,
            'Date': date_str,
            'Time': time_str,
            'Status': 'Present'
        }
        
        # Append to CSV
        df = pd.read_csv(ATTENDANCE_FILE)
        df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        
        return True, f"Attendance marked successfully for {name} at {time_str}"
    except Exception as e:
        print(f"Error marking attendance: {e}")
        return False, f"Error marking attendance: {str(e)}"

def get_all_attendance():
    """
    Get all attendance records
    
    Returns:
        DataFrame or empty DataFrame if file doesn't exist
    """
    ensure_attendance_file()
    
    try:
        df = pd.read_csv(ATTENDANCE_FILE)
        # Sort by date and time (most recent first)
        if not df.empty:
            df = df.sort_values(by=['Date', 'Time'], ascending=False)
        return df
    except Exception as e:
        print(f"Error reading attendance: {e}")
        return pd.DataFrame(columns=['Roll Number', 'Name', 'Date', 'Time', 'Status'])

def get_attendance_by_date(date):
    """
    Get attendance records for a specific date
    
    Args:
        date: date string (YYYY-MM-DD)
    
    Returns:
        DataFrame with records for that date
    """
    df = get_all_attendance()
    
    if df.empty:
        return df
    
    return df[df['Date'] == date]

def get_attendance_stats():
    """
    Get basic attendance statistics
    
    Returns:
        dict with stats
    """
    df = get_all_attendance()
    
    if df.empty:
        return {
            'total_records': 0,
            'unique_students': 0,
            'dates_covered': 0
        }
    
    return {
        'total_records': len(df),
        'unique_students': df['Roll Number'].nunique(),
        'dates_covered': df['Date'].nunique()
    }

def delete_attendance_record(roll_no, date):
    """
    Delete a specific attendance record (admin function)
    
    Args:
        roll_no: student roll number
        date: date string (YYYY-MM-DD)
    
    Returns:
        (success, message)
    """
    ensure_attendance_file()
    
    try:
        df = pd.read_csv(ATTENDANCE_FILE)
        
        # Find and remove the record
        initial_len = len(df)
        df = df[~((df['Roll Number'] == roll_no) & (df['Date'] == date))]
        
        if len(df) < initial_len:
            df.to_csv(ATTENDANCE_FILE, index=False)
            return True, "Record deleted successfully"
        else:
            return False, "Record not found"
    except Exception as e:
        print(f"Error deleting record: {e}")
        return False, f"Error: {str(e)}"
