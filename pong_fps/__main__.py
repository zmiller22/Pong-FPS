"""Entry point for ``python -m pong_fps``.

Launches the interactive, human-playable first-person Pong window
via :func:`pong_fps.play.main`.  Close the window or press **Escape**
to quit.
"""

from .play import main

main()
