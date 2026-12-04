"""Example adapter that holds the initial box and learns a presence score per sensor state."""
import json

from rgbd_miss import Prediction
from rgbd_miss.datasets import load_sources
from rgbd_miss.train_loop import train_epoch as train_replays


class PresenceTrainer:
    def __init__(self, checkpoint=None):
        self.confidence = {'11': 0.5, '10': 0.5, '01': 0.5}
        if checkpoint is not None:
            self.confidence = json.loads(checkpoint.read_text(encoding='utf-8'))

    def initialize(self, frame, init_box):
        self.box = init_box

    def predict(self, frame, *, context_only):
        key = ''.join(map(str, frame.availability))
        return key, self.confidence[key]

    def loss(self, output, presence, box):
        key, score = output
        # Gradient of half the squared error with respect to the presence score.
        return key, score - presence

    def optimize(self, losses):
        for key, derivative in losses:
            self.confidence[key] -= 0.25 * derivative / len(losses)

    def save(self, path):
        path.write_text(json.dumps(self.confidence), encoding='utf-8')

    def track(self, frame):
        _, score = self.predict(frame, context_only=True)
        return Prediction(self.box, score)


def make_trainer(*, stage, seed, checkpoint):
    """Training factory called by the CLI with stage, seed and initial weights."""
    return PresenceTrainer(checkpoint)


def make_tracker(*, checkpoint):
    return PresenceTrainer(checkpoint)


def train_epoch(config, trainer, *, seed, epoch, opportunities, stage='A', steps=8):
    """Use a prebuilt trainer from an existing Python script with the same replay loop."""
    train_replays(load_sources(config)['train'], trainer, seed=seed, epoch=epoch,
                  opportunities=opportunities, stage=stage, steps=steps)
