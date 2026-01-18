/**
 * AI Attendance Tracker - JavaScript Utilities
 * Common functions used across pages
 */

// Utility function to show messages
function showMessage(elementId, message, type = 'info') {
    const element = document.getElementById(elementId);
    if (!element) return;

    element.textContent = message;
    element.className = `message-box ${type}`;
    element.style.display = 'block';

    // Auto-hide after 5 seconds
    setTimeout(() => {
        element.style.display = 'none';
    }, 5000);
}

// Check camera availability
async function checkCameraAvailability() {
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(device => device.kind === 'videoinput');
        return videoDevices.length > 0;
    } catch (err) {
        console.error('Error checking camera:', err);
        return false;
    }
}

// Format date to YYYY-MM-DD
function formatDate(date) {
    const d = new Date(date);
    const year = d.getFullYear();
    const month = String(d.getMonth() + 1).padStart(2, '0');
    const day = String(d.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}`;
}

// Format time to HH:MM:SS
function formatTime(date) {
    const d = new Date(date);
    const hours = String(d.getHours()).padStart(2, '0');
    const minutes = String(d.getMinutes()).padStart(2, '0');
    const seconds = String(d.getSeconds()).padStart(2, '0');
    return `${hours}:${minutes}:${seconds}`;
}

// Validate form inputs
function validateFormInputs(formData) {
    for (const [key, value] of formData.entries()) {
        if (!value || value.trim() === '') {
            return { valid: false, message: `${key} is required!` };
        }
    }
    return { valid: true };
}

// Log to console with timestamp
function log(message, type = 'info') {
    const timestamp = new Date().toISOString();
    const prefix = `[${timestamp}] [${type.toUpperCase()}]`;
    console.log(prefix, message);
}

// Show loading state on button
function setButtonLoading(buttonId, isLoading, loadingText = 'Loading...', normalText = 'Submit') {
    const button = document.getElementById(buttonId);
    if (!button) return;

    if (isLoading) {
        button.disabled = true;
        button.dataset.originalText = button.textContent;
        button.textContent = loadingText;
    } else {
        button.disabled = false;
        button.textContent = button.dataset.originalText || normalText;
    }
}

// Export functions
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        showMessage,
        checkCameraAvailability,
        formatDate,
        formatTime,
        validateFormInputs,
        log,
        setButtonLoading
    };
}
