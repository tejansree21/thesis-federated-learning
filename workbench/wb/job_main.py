"""Entry point the server uses to run a job in its own process: python -m wb.job_main <session_dir>"""
import sys

from .job import run_job

if __name__ == "__main__":
    run_job(sys.argv[1])
