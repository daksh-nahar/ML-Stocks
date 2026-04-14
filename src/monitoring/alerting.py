"""
Alerting - sends structured alerts when system anomalies are detected.

Currently supports:
  - Console output (always)
  - Email via SMTP (optional, if ALERT_EMAIL_* vars are set in .env)
"""
from __future__ import annotations

import logging
import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Literal

logger = logging.getLogger(__name__)

AlertLevel = Literal["INFO", "WARNING", "CRITICAL"]

_PREFIX = {
    "INFO":     "ℹ️  [INFO]",
    "WARNING":  "[WARN]  [WARNING]",
    "CRITICAL": "🚨 [CRITICAL]",
}


def send_alert(message: str, level: AlertLevel = "WARNING") -> None:
    """
    Send a structured alert to all configured channels.

    Args:
        message: Human-readable alert message
        level: Severity - INFO | WARNING | CRITICAL
    """
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    formatted = f"{_PREFIX.get(level, '[ALERT]')} {timestamp} - {message}"

    # Always log to console
    if level == "CRITICAL":
        logger.critical(formatted)
    elif level == "WARNING":
        logger.warning(formatted)
    else:
        logger.info(formatted)

    print(formatted)

    # Optional: SMTP email
    _try_send_email(subject=f"ML Stocks Alert [{level}]", body=formatted)


def _try_send_email(subject: str, body: str) -> None:
    """
    Attempt to send an email alert if SMTP credentials are configured in .env.
    Silently skips if any required env var is missing.
    """
    smtp_host = os.getenv("ALERT_SMTP_HOST")
    smtp_port = os.getenv("ALERT_SMTP_PORT", "587")
    smtp_user = os.getenv("ALERT_SMTP_USER")
    smtp_pass = os.getenv("ALERT_SMTP_PASS")
    to_addr   = os.getenv("ALERT_EMAIL_TO")

    if not all([smtp_host, smtp_user, smtp_pass, to_addr]):
        return  # Email not configured - silently skip

    try:
        msg = MIMEMultipart()
        msg["From"] = smtp_user
        msg["To"] = to_addr
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP(smtp_host, int(smtp_port)) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, to_addr, msg.as_string())

        logger.info(f"Alert email sent to {to_addr}")
    except Exception as e:
        logger.warning(f"Failed to send alert email: {e}")
