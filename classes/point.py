from dataclasses import dataclass
from typing import Optional


@dataclass
class Point:
	TIMESTAMP: float
	BVP: float
	ACC_X: float
	ACC_Y: float
	ACC_Z: float
	TEMP: float
	EDA: float
	HR: float
	IBI: Optional[float] = None
	Sleep_Stage: Optional[str] = None
	Obstructive_Apnea: Optional[float] = None
	Central_Apnea: Optional[float] = None
	Hypopnea: Optional[float] = None
	Multiple_Events: Optional[float] = None
