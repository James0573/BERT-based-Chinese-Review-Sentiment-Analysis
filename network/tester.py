"""最终测试只使用已保存的模型和阈值。"""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "network"

from .validation import main

if __name__ == "__main__":
    main("test")
