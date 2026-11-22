class PatientInfo:
    """Information for a single patient."""

    def __init__(
        self,
        sid: str,
        age: float,
        gender: str,
        bmi: float,
        oahi: float,
        ahi: float,
        mean_sa_o2: float,
        arousal_index: float,
        medical_history: str,
        sleep_disorders: str,
    ):
        self.sid = sid
        self.age = age
        self.gender = gender
        self.bmi = bmi
        self.oahi = oahi
        self.ahi = ahi
        self.mean_sa_o2 = mean_sa_o2
        self.arousal_index = arousal_index
        self.medical_history = medical_history
        self.sleep_disorders = sleep_disorders

    def __repr__(self) -> str:
        return (
            f"PatientInfo(sid={self.sid!r}, age={self.age!r}, "
            f"gender={self.gender!r}, bmi={self.bmi!r}, oahi={self.oahi!r}, "
            f"ahi={self.ahi!r}, mean_sa_o2={self.mean_sa_o2!r}, "
            f"arousal_index={self.arousal_index!r}, "
            f"medical_history={self.medical_history!r}, "
            f"sleep_disorders={self.sleep_disorders!r})"
        )
