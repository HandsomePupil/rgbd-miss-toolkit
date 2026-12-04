"""Working adapter for checking a third-party installation. Predicts the initialization box."""
from rgbd_miss import Prediction


class HoldTracker:
    def initialize(self, observation, init_box):
        self.box = init_box

    def track(self, observation):
        return Prediction(self.box, 1.0)


def make_tracker():
    return HoldTracker()
