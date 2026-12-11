"""Remember the chairs the camera has seen, in the odometry frame, and vote on which one is red.

One bad frame (a grey chair next to the red one) must not decide the target, so every
detection adds a vote to the nearest track and the target is the track that is red in
most of its votes.
"""
import math
import os

MATCH = 0.7           # m; a detection this close to a track is the same chair
BEARING_MATCH = 0.09  # rad; for a detection with no range, match by direction instead
CONFIRM_VOTES = 6
CONFIRM_SHARE = 0.75
RANGE_METHOD = os.environ.get("RANGE_METHOD", "both")
SMOOTH = 0.4          # weight of the newest position; odometry drifts, so recent beats old


class Track:
    def __init__(self, xy, now):
        self.xy = xy
        self.votes = self.red_votes = 0
        self.seen = now
        self.range = self.bearing = None  # latest camera view of it
        self.camera = None

    @property
    def red_share(self):
        return self.red_votes / self.votes if self.votes else 0.0

    @property
    def confirmed(self):
        return self.votes >= CONFIRM_VOTES and self.red_share >= CONFIRM_SHARE


def best_range(detection):
    """Floor contact when the feet are visible, else the known-height estimate.

    RANGE_METHOD=floor or height uses that one estimator alone (the ablation in brief 4.3).
    """
    if RANGE_METHOD == 'floor':
        return detection['range_floor']
    if RANGE_METHOD == 'height':
        return detection['range_height']
    return detection['range_floor'] if detection['range_floor'] is not None else detection['range_height']


def project(camera, bearing, distance):
    """Point `distance` away from camera (x, y, yaw) in direction `bearing` (left positive)."""
    heading = camera[2] + bearing
    return camera[0] + distance * math.cos(heading), camera[1] + distance * math.sin(heading)


class Tracker:
    def __init__(self):
        self.tracks = []

    def update(self, now, camera, detections):
        """camera is (x, y, yaw) in odom when the image was taken. Returns the tracks touched."""
        touched = []
        for d in detections:
            r = best_range(d)
            if r is not None:
                xy = project(camera, d['bearing'], r)
                track = min((t for t in self.tracks if math.dist(t.xy, xy) < MATCH),
                            key=lambda t: math.dist(t.xy, xy), default=None)
                if track is None:
                    track = Track(xy, now)
                    self.tracks.append(track)
                else:
                    track.xy = ((1 - SMOOTH) * track.xy[0] + SMOOTH * xy[0],
                                (1 - SMOOTH) * track.xy[1] + SMOOTH * xy[1])
            else:
                # no range: only usable as a vote for the track that lies in that direction
                def off(t):
                    return abs(math.remainder(math.atan2(t.xy[1] - camera[1], t.xy[0] - camera[0])
                                              - camera[2] - d['bearing'], math.tau))
                track = min(self.tracks, key=off, default=None)
                if track is None or off(track) > BEARING_MATCH:
                    continue
            track.votes += 1
            track.red_votes += bool(d['red'])
            track.seen = now
            track.range, track.bearing, track.camera = r, d['bearing'], camera
            touched.append(track)
        return touched

    def target(self):
        """The confirmed red track with the most red votes, or None."""
        sure = [t for t in self.tracks if t.confirmed]
        return max(sure, key=lambda t: t.red_votes, default=None)
