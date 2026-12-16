"""build_final_slides.py - Final presentation: runs final_slides_head.py + final_slides_body.py."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "final_slides_head.py"), encoding="utf-8").read() + "\n" + \
      open(os.path.join(HERE, "final_slides_body.py"), encoding="utf-8").read()
exec(compile(src, "final_slides", "exec"), {"__file__": os.path.join(HERE, "final_slides_head.py")})
