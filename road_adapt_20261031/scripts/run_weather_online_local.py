"""Run the isolated online-weather baseline after the documented checks."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

if __name__=='__main__':
    from weather_online_training import main
    main()
