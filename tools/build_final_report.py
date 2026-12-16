"""build_final_report.py - Final report (Word): runs final_report_head.py + final_report_body.py."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "final_report_head.py"), encoding="utf-8").read() + "\n" + \
      open(os.path.join(HERE, "final_report_body.py"), encoding="utf-8").read()
exec(compile(src, "final_report", "exec"), {"__file__": os.path.join(HERE, "final_report_head.py")})
