from dataclasses import dataclass, field
from typing import List

from .point import Point


@dataclass
class Signals:
    points: List[Point] = field(default_factory=list)
